"""Ultra-Memory-Safe 5-Fold CatBoost Trainer with Per-Fold Disk Checkpointing & Repro Audit."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import catboost as cb
import numpy as np
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.metrics import compute_macro_f1, compute_per_class_f1
from shared.seeding import seed_everything
from shared.utils import load_pickle, save_pickle, timer
from task_1.src.config import (
    FOLDS_PATH,
    ID2LABEL,
    MODELS_DIR,
    N_FOLDS,
    NUM_CLASSES,
    OOF_DIR,
    PREDS_DIR,
    SEED,
    TARGET_CLASSES,
)
from task_1.src.entity_features import build_or_load_fold_entity_features
from task_1.src.features import (
    DECOY_AND_NOISE_COLS,
    HIGH_VAR_NOMINAL_CATS,
    InFoldFeatureTransformer,
    prepare_feature_parquets,
)
from task_1.src.optimize_f1 import fit_macro_f1_multipliers


def predict_from_artifact(
    artifact_path: Path,
    test_parquet_path: Path,
    folds: np.ndarray,
    y_true: np.ndarray,
    tr_pq: Path,
) -> np.ndarray:
    """Load saved CatBoost pickle bundle (or fold cbm paths) and run deterministic inference."""
    bundle = load_pickle(artifact_path)
    model_paths = bundle["model_paths"]
    transformers = bundle["transformers"]
    drop_cols = set(bundle["drop_cols"])
    fold_indices = bundle["fold_indices"]

    base_test_pl = pl.read_parquet(test_parquet_path)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for f_idx, m_path, transformer in zip(fold_indices, model_paths, transformers):
        _, _, te_ent = build_or_load_fold_entity_features(
            f_idx, folds, y_true, tr_pq, test_parquet_path, use_cache=True
        )
        cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
        del te_ent
        x_te = transformer.transform(cur_te_pl)
        del cur_te_pl

        model = cb.CatBoostClassifier()
        resolved_path = Path(m_path)
        if not resolved_path.exists():
            resolved_path = MODELS_DIR / resolved_path.parent.name / resolved_path.name
        model.load_model(str(resolved_path))
        probs = model.predict_proba(x_te).astype(np.float32)
        del x_te, model
        test_probs += probs / len(model_paths)
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Memory-Safe 5-Fold CatBoost Trainer for Task 1")
    parser.add_argument("--exp-name", type=str, default="v07_entity")
    parser.add_argument("--iterations", type=int, default=950)
    parser.add_argument("--learning-rate", type=float, default=0.13)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--l2-leaf-reg", type=float, default=6.0)
    parser.add_argument("--rsm", type=float, default=0.45)
    parser.add_argument("--border-count", type=int, default=128)
    parser.add_argument("--early-stopping", type=int, default=40)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--fold-only", type=int, default=-1)
    parser.add_argument("--resume", action="store_true", help="Reuse completed fold checkpoints if present")
    parser.add_argument("--finalize", action="store_true", help="Assemble all 5 saved fold checkpoints into final artifacts")
    parser.add_argument("--verify-reload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)
    print("=" * 80)
    print(
        f"TASK 1 CATBOOST TRAINER | exp={args.exp_name} | depth={args.depth} "
        f"| lr={args.learning_rate} | rsm={args.rsm} | l2={args.l2_leaf_reg} | threads={args.n_jobs}"
    )
    print("=" * 80)

    folds_pl = pl.read_parquet(FOLDS_PATH)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    customer_ids = folds_pl["customer_id"].to_numpy()
    del folds_pl
    gc.collect()

    tr_pq, te_pq, base_num_cols, base_cat_cols = prepare_feature_parquets("relational", use_cache=True)
    drop_cols = set(DECOY_AND_NOISE_COLS) | set(HIGH_VAR_NOMINAL_CATS)
    num_cols = [c for c in base_num_cols if c not in drop_cols]
    cat_cols = [c for c in base_cat_cols if c not in drop_cols]

    tr_e0, _, _ = build_or_load_fold_entity_features(0, folds, y_true, tr_pq, te_pq, use_cache=True)
    entity_cols = tr_e0.columns
    del tr_e0
    gc.collect()

    num_cols = num_cols + entity_cols
    feature_names = num_cols + cat_cols
    select_base_cols = [c for c in (base_num_cols + base_cat_cols) if c not in drop_cols]

    print(f"  Active features: {len(feature_names)} (Num={len(num_cols)}, Cat={len(cat_cols)})")

    ckpt_dir = MODELS_DIR / f"cat_{args.exp_name}_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_train = len(y_true)
    oof_probs = np.zeros((n_train, NUM_CLASSES), dtype=np.float32)
    fold_model_paths: list[Path] = []
    fold_transformers: list[InFoldFeatureTransformer] = []
    fold_scores: list[float] = []
    fold_logloss: list[float] = []
    unseen_cust_mask = np.zeros(n_train, dtype=bool)
    run_folds = [args.fold_only] if args.fold_only >= 0 else list(range(N_FOLDS))
    effective_resume = bool(args.resume or args.finalize)

    with timer(f"CatBoost Training ({args.exp_name})"):
        for fold_idx in run_folds:
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]

            tr_cust_set = set(customer_ids[tr_idx])
            va_unseen = np.array([c not in tr_cust_set for c in customer_ids[va_idx]], dtype=bool)
            unseen_cust_mask[va_idx] = va_unseen
            y_va = y_true[va_idx]

            f_cbm = ckpt_dir / f"fold{fold_idx}.cbm"
            f_meta = ckpt_dir / f"fold{fold_idx}_meta.pkl"
            f_va_npy = ckpt_dir / f"fold{fold_idx}_va.npy"

            if effective_resume and f_cbm.exists() and f_meta.exists() and f_va_npy.exists():
                meta = load_pickle(f_meta)
                va_probs = np.load(f_va_npy)
                oof_probs[va_idx] = va_probs
                fold_model_paths.append(f_cbm)
                fold_transformers.append(meta["transformer"])
                fold_scores.append(meta["fold_f1"])
                fold_logloss.append(meta["best_ll"])
                print(
                    f"  [Fold {fold_idx} RESUMED] best_iter={meta['best_it']:4d} | "
                    f"LogLoss={meta['best_ll']:.5f} | Macro F1={meta['fold_f1']:.5f}"
                )
                continue
            if args.finalize:
                raise FileNotFoundError(f"Missing fold checkpoint for fold {fold_idx} in {ckpt_dir}")

            fold_lf = pl.DataFrame({"_fold": folds}).lazy()

            # Step A: Build train_pool strictly freeing tr_pl and x_tr immediately
            tr_ent, va_ent, _ = build_or_load_fold_entity_features(
                fold_idx, folds, y_true, tr_pq, te_pq, use_cache=True
            )
            del va_ent  # reload only after tr_pool is built!
            tr_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") != fold_idx)
                .drop("_fold")
                .collect()
            )
            tr_pl = pl.concat([tr_pl, tr_ent], how="horizontal")
            del tr_ent
            gc.collect()

            transformer = InFoldFeatureTransformer(num_cols=num_cols, cat_cols=cat_cols)
            x_tr = transformer.fit_transform(tr_pl)
            del tr_pl
            gc.collect()

            train_pool = cb.Pool(x_tr, label=y_true[tr_idx])
            del x_tr
            gc.collect()

            # Step B: Build val_pool cleanly
            _, va_ent, _ = build_or_load_fold_entity_features(
                fold_idx, folds, y_true, tr_pq, te_pq, use_cache=True
            )
            va_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") == fold_idx)
                .drop("_fold")
                .collect()
            )
            va_pl = pl.concat([va_pl, va_ent], how="horizontal")
            del va_ent
            gc.collect()

            x_va = transformer.transform(va_pl)
            del va_pl
            gc.collect()

            val_pool = cb.Pool(x_va, label=y_va)
            del x_va
            gc.collect()

            model = cb.CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                iterations=args.iterations,
                learning_rate=args.learning_rate,
                depth=args.depth,
                l2_leaf_reg=args.l2_leaf_reg,
                rsm=args.rsm,
                border_count=args.border_count,
                early_stopping_rounds=args.early_stopping,
                thread_count=args.n_jobs,
                random_seed=SEED + fold_idx,
                verbose=200,
            )
            model.fit(train_pool, eval_set=val_pool, use_best_model=True)

            va_probs = model.predict_proba(val_pool).astype(np.float32)
            best_ll = float(model.get_best_score()["validation"]["MultiClass"])
            best_it = int(model.get_best_iteration())

            # Save fold checkpoint to disk and free model + pools immediately
            model.save_model(str(f_cbm))
            del model, train_pool, val_pool
            gc.collect()

            oof_probs[va_idx] = va_probs
            va_preds = np.argmax(va_probs, axis=1)
            fold_f1 = compute_macro_f1(y_va, va_preds)
            unseen_f1 = compute_macro_f1(y_va[va_unseen], va_preds[va_unseen])

            np.save(f_va_npy, va_probs)
            save_pickle(
                {
                    "transformer": transformer,
                    "fold_f1": fold_f1,
                    "best_ll": best_ll,
                    "best_it": best_it,
                },
                f_meta,
            )

            fold_scores.append(fold_f1)
            fold_logloss.append(best_ll)
            fold_model_paths.append(f_cbm)
            fold_transformers.append(transformer)

            print(
                f"  [Fold {fold_idx}] best_iter={best_it:4d} | "
                f"LogLoss={best_ll:.5f} | Macro F1={fold_f1:.5f} | Unseen-Cust F1={unseen_f1:.5f}"
            )

    if args.fold_only >= 0:
        va_idx = np.where(folds == args.fold_only)[0]
        va_probs = oof_probs[va_idx]
        y_va = y_true[va_idx]
        w_tmp = fit_macro_f1_multipliers(va_probs, y_va)
        opt_f1 = compute_macro_f1(y_va, np.argmax(va_probs * w_tmp[None, :], axis=1))
        print(f"\n[FOLD {args.fold_only} DIAGNOSTIC] Opt-F1 = {opt_f1:.5f}")
        return

    oof_preds = np.argmax(oof_probs, axis=1)
    overall_f1 = compute_macro_f1(y_true, oof_preds)
    unseen_overall_f1 = compute_macro_f1(y_true[unseen_cust_mask], oof_preds[unseen_cust_mask])
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    mean_ll = float(np.mean(fold_logloss))
    per_class = compute_per_class_f1(y_true, oof_preds, TARGET_CLASSES)

    print("\n" + "-" * 80)
    print(f"CatBoost OOF LogLoss (Mean)             : {mean_ll:.5f}")
    print(f"CatBoost OOF Macro F1 (Overall)         : {overall_f1:.5f}")
    print(f"CatBoost Fold Macro F1 (Mean ± Std)     : {mean_f1:.5f} ± {std_f1:.5f}")
    print(f"CatBoost OOF Macro F1 (Unseen Customers): {unseen_overall_f1:.5f}")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        print(f"  - {cls_name:22s}: F1={per_class[cls_name]:.5f}")

    model_path = MODELS_DIR / f"cat_{args.exp_name}.pkl"
    oof_path = OOF_DIR / f"oof_cat_{args.exp_name}.npy"
    test_pred_path = PREDS_DIR / f"test_cat_{args.exp_name}.npy"

    bundle = {
        "model_paths": fold_model_paths,
        "transformers": fold_transformers,
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "drop_cols": sorted(drop_cols),
        "fold_indices": run_folds,
        "id2label": ID2LABEL,
        "seed": SEED,
        "cv_score": overall_f1,
        "cv_logloss": mean_ll,
        "fold_scores": fold_scores,
    }
    save_pickle(bundle, model_path)
    np.save(oof_path, oof_probs)

    with timer("CatBoost Test Set 5-Fold Inference"):
        test_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
    np.save(test_pred_path, test_probs)
    print(f"\n[SAVED] Model bundle -> {model_path}")
    print(f"[SAVED] OOF probs    -> {oof_path}")
    print(f"[SAVED] Test probs   -> {test_pred_path}")

    if args.verify_reload:
        with timer("Verify CatBoost reload consistency"):
            reloaded_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
            max_abs_diff = float(np.max(np.abs(reloaded_probs - test_probs)))
            print(f"  Reload vs In-Memory Test Probs max_abs_diff = {max_abs_diff:.2e}")
            assert max_abs_diff < 1e-6, f"Artifact reload mismatch: {max_abs_diff}"


if __name__ == "__main__":
    main()
