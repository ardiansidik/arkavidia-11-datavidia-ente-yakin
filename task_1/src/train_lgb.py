"""Memory-Safe 5-Fold LightGBM Trainer with Out-of-Core Parquet Streaming, Entity TE & Repro Audit."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.metrics import compute_macro_f1, compute_per_class_f1, validate_submission
from shared.seeding import seed_everything
from shared.utils import load_pickle, save_pickle, timer
from task_1.src.config import (
    FOLDS_PATH,
    ID2LABEL,
    ID_COL,
    MODELS_DIR,
    N_FOLDS,
    NUM_CLASSES,
    OOF_DIR,
    PREDS_DIR,
    SAMPLE_SUB_PATH,
    SEED,
    TARGET_CLASSES,
    TARGET_COL,
    TEST_DIR,
)
from task_1.src.cv import generate_and_verify_folds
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
    folds: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    tr_pq: Path | None = None,
) -> np.ndarray:
    """Load saved pickle bundle and run deterministic ensemble inference."""
    bundle = load_pickle(artifact_path)
    models = bundle["models"]
    transformers = bundle["transformers"]
    drop_cols = set(bundle.get("drop_cols", []))
    add_entity_te = bool(bundle.get("add_entity_te", False))
    fold_indices = bundle.get("fold_indices", list(range(len(models))))

    base_test_pl = pl.read_parquet(test_parquet_path)
    if drop_cols:
        keep = [c for c in base_test_pl.columns if c not in drop_cols]
        base_test_pl = base_test_pl.select(keep)

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for f_idx, model, transformer in zip(fold_indices, models, transformers):
        if add_entity_te:
            assert folds is not None and y_true is not None and tr_pq is not None
            _, _, te_ent = build_or_load_fold_entity_features(
                f_idx, folds, y_true, tr_pq, test_parquet_path, use_cache=True
            )
            cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
            del te_ent
        else:
            cur_te_pl = base_test_pl

        x_te = transformer.transform(cur_te_pl)
        if add_entity_te:
            del cur_te_pl
        probs = (
            model.predict_proba(x_te).astype(np.float32)
            if hasattr(model, "predict_proba")
            else model.predict(x_te).astype(np.float32)
        )
        test_probs += probs / len(models)
        del x_te
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Memory-Safe 5-Fold LightGBM Trainer for Task 1")
    parser.add_argument(
        "--feature-set",
        type=str,
        default="relational",
        choices=["baseline", "master", "relational"],
    )
    parser.add_argument("--exp-name", type=str, default="v05_entity")
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--feature-fraction", type=float, default=0.75)
    parser.add_argument("--lambda-l1", type=float, default=0.0)
    parser.add_argument("--lambda-l2", type=float, default=0.0)
    parser.add_argument("--extra-trees", action="store_true")
    parser.add_argument("--early-stopping", type=int, default=40)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--prune-noise", action="store_true", help="Drop verified decoy/zero-split columns")
    parser.add_argument("--drop-high-card-cats", action="store_true", help="Drop kota_asal/tujuan/package_id/promo_id raw splits")
    parser.add_argument("--add-entity-te", action="store_true", help="Add strictly leak-free Nested Inner-OOF Entity TE & profiles")
    parser.add_argument("--fold-only", type=int, default=-1, help="Run only specific fold index (e.g. 0) for rapid ablation")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--verify-reload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)
    print("=" * 80)
    print(
        f"TASK 1 LIGHTGBM TRAINER | exp={args.exp_name} | feature_set={args.feature_set} | "
        f"prune_noise={args.prune_noise} | drop_hc={args.drop_high_card_cats} | entity_te={args.add_entity_te}"
    )
    print("=" * 80)

    with timer("Load locked CV folds"):
        if FOLDS_PATH.exists():
            folds_pl = pl.read_parquet(FOLDS_PATH)
        else:
            folds_pl = generate_and_verify_folds(force=True)

    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    customer_ids = folds_pl["customer_id"].to_numpy()
    del folds_pl
    gc.collect()

    with timer(f"Prepare feature parquets '{args.feature_set}'"):
        tr_pq, te_pq, base_num_cols, base_cat_cols = prepare_feature_parquets(
            feature_set=args.feature_set,
            use_cache=not args.no_cache,
        )

    drop_cols: set[str] = set()
    if args.prune_noise:
        drop_cols.update(DECOY_AND_NOISE_COLS)
    if args.drop_high_card_cats:
        drop_cols.update(HIGH_VAR_NOMINAL_CATS)

    num_cols = [c for c in base_num_cols if c not in drop_cols]
    cat_cols = [c for c in base_cat_cols if c not in drop_cols]

    # Peek entity column names if --add-entity-te
    entity_cols: list[str] = []
    if args.add_entity_te:
        with timer("Build/Load Nested Inner-OOF Entity Features (check schema)"):
            tr_e0, _, _ = build_or_load_fold_entity_features(
                0, folds, y_true, tr_pq, te_pq, use_cache=not args.no_cache
            )
            entity_cols = tr_e0.columns
            del tr_e0
            gc.collect()
        num_cols = num_cols + entity_cols

    cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
    feature_names = num_cols + cat_cols
    print(
        f"  Active features: {len(feature_names)} (Num={len(num_cols)}, Cat={len(cat_cols)}, Entity={len(entity_cols)})"
    )

    n_train = len(y_true)
    oof_probs = np.zeros((n_train, NUM_CLASSES), dtype=np.float32)
    fold_models: list[lgb.Booster] = []
    fold_transformers: list[InFoldFeatureTransformer] = []
    fold_scores: list[float] = []
    fold_logloss: list[float] = []
    unseen_cust_mask = np.zeros(n_train, dtype=bool)

    run_folds = [args.fold_only] if args.fold_only >= 0 else list(range(N_FOLDS))
    select_base_cols = [c for c in (base_num_cols + base_cat_cols) if c not in drop_cols]

    with timer(f"LightGBM Training ({args.exp_name})"):
        for fold_idx in run_folds:
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]

            tr_cust_set = set(customer_ids[tr_idx])
            va_unseen = np.array([c not in tr_cust_set for c in customer_ids[va_idx]], dtype=bool)
            unseen_cust_mask[va_idx] = va_unseen

            params = {
                "objective": "multiclass",
                "num_class": NUM_CLASSES,
                "metric": "multi_logloss",
                "boosting_type": "gbdt",
                "learning_rate": args.learning_rate,
                "num_leaves": args.num_leaves,
                "min_child_samples": args.min_child_samples,
                "subsample": 0.8,
                "subsample_freq": 1,
                "feature_fraction": args.feature_fraction,
                "lambda_l1": args.lambda_l1,
                "lambda_l2": args.lambda_l2,
                "extra_trees": args.extra_trees,
                "max_bin": 255,
                "bin_construct_sample_cnt": 100000,
                "n_jobs": args.n_jobs,
                "seed": SEED + fold_idx,
                "verbose": -1,
            }

            if args.add_entity_te:
                tr_ent, va_ent, _ = build_or_load_fold_entity_features(
                    fold_idx, folds, y_true, tr_pq, te_pq, use_cache=not args.no_cache
                )

            fold_lf = pl.DataFrame({"_fold": folds}).lazy()
            tr_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") != fold_idx)
                .drop("_fold")
                .collect()
            )
            if args.add_entity_te:
                tr_pl = pl.concat([tr_pl, tr_ent], how="horizontal")
                del tr_ent
                gc.collect()

            transformer = InFoldFeatureTransformer(num_cols=num_cols, cat_cols=cat_cols)
            x_tr = transformer.fit_transform(tr_pl)
            del tr_pl
            gc.collect()

            dtrain = lgb.Dataset(
                x_tr,
                label=y_true[tr_idx],
                feature_name=feature_names,
                categorical_feature=cat_indices,
                params=params,
                free_raw_data=True,
            ).construct()
            del x_tr
            gc.collect()

            va_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") == fold_idx)
                .drop("_fold")
                .collect()
            )
            if args.add_entity_te:
                va_pl = pl.concat([va_pl, va_ent], how="horizontal")
                del va_ent
                gc.collect()

            x_va = transformer.transform(va_pl)
            del va_pl
            gc.collect()

            dval = lgb.Dataset(
                x_va,
                label=y_true[va_idx],
                reference=dtrain,
                categorical_feature=cat_indices,
                params=params,
                free_raw_data=True,
            ).construct()

            evals_result: dict = {}
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=args.n_estimators,
                valid_sets=[dval],
                valid_names=["valid_0"],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=args.early_stopping, verbose=False),
                    lgb.log_evaluation(period=200),
                    lgb.record_evaluation(evals_result),
                ],
            )
            del dtrain, dval
            gc.collect()

            va_probs = booster.predict(x_va, num_iteration=booster.best_iteration).astype(np.float32)
            del x_va
            gc.collect()

            oof_probs[va_idx] = va_probs
            va_preds = np.argmax(va_probs, axis=1)
            y_va = y_true[va_idx]
            fold_f1 = compute_macro_f1(y_va, va_preds)
            unseen_f1 = compute_macro_f1(y_va[va_unseen], va_preds[va_unseen])
            best_ll = float(evals_result["valid_0"]["multi_logloss"][booster.best_iteration - 1])
            fold_scores.append(fold_f1)
            fold_logloss.append(best_ll)

            print(
                f"  [Fold {fold_idx}] best_iter={booster.best_iteration:4d} | "
                f"LogLoss={best_ll:.5f} | Macro F1={fold_f1:.5f} | "
                f"Unseen-Cust F1={unseen_f1:.5f}"
            )

            fold_models.append(booster)
            fold_transformers.append(transformer)

    if args.fold_only >= 0:
        # Print single-fold diagnostics & quick in-fold opt F1 estimate
        va_idx = np.where(folds == args.fold_only)[0]
        va_probs = oof_probs[va_idx]
        y_va = y_true[va_idx]
        w_tmp = fit_macro_f1_multipliers(va_probs, y_va)
        opt_f1 = compute_macro_f1(y_va, np.argmax(va_probs * w_tmp[None, :], axis=1))
        print(f"\n[FOLD {args.fold_only} DIAGNOSTIC] Opt-F1 (upper bound on fold) = {opt_f1:.5f}")
        avg_imp = fold_models[0].feature_importance(importance_type="gain")
        top_idx = np.argsort(avg_imp)[::-1][:25]
        print("Top 25 Features by Gain:")
        for idx in top_idx:
            print(f"  - {feature_names[idx]:28s}: {avg_imp[idx]:12.1f}")
        return

    # Full 5-Fold Metrics
    oof_preds = np.argmax(oof_probs, axis=1)
    overall_f1 = compute_macro_f1(y_true, oof_preds)
    unseen_overall_f1 = compute_macro_f1(y_true[unseen_cust_mask], oof_preds[unseen_cust_mask])
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    mean_ll = float(np.mean(fold_logloss))
    per_class = compute_per_class_f1(y_true, oof_preds, TARGET_CLASSES)

    print("\n" + "-" * 80)
    print(f"OOF LogLoss (Mean)             : {mean_ll:.5f}")
    print(f"OOF Macro F1 (Overall)         : {overall_f1:.5f}")
    print(f"Fold Macro F1 (Mean ± Std)     : {mean_f1:.5f} ± {std_f1:.5f}")
    print(f"OOF Macro F1 (Unseen Customers): {unseen_overall_f1:.5f}")
    print("\nPer-Class OOF F1:")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        true_pct = (y_true == cls_idx).mean() * 100.0
        pred_pct = (oof_preds == cls_idx).mean() * 100.0
        print(
            f"  - {cls_name:22s}: F1={per_class[cls_name]:.5f} | "
            f"true_pct={true_pct:6.2f}% | pred_pct={pred_pct:6.2f}%"
        )

    avg_imp = np.mean([m.feature_importance(importance_type="gain") for m in fold_models], axis=0)
    top_idx = np.argsort(avg_imp)[::-1][:30]
    print("\nTop 30 Features by Gain Importance:")
    for idx in top_idx:
        print(f"  - {feature_names[idx]:28s}: {avg_imp[idx]:12.1f}")

    model_path = MODELS_DIR / f"lgb_{args.exp_name}.pkl"
    oof_path = OOF_DIR / f"oof_lgb_{args.exp_name}.npy"
    test_pred_path = PREDS_DIR / f"test_lgb_{args.exp_name}.npy"
    sub_path = PREDS_DIR / f"sub_{args.exp_name}.csv"

    bundle = {
        "models": fold_models,
        "transformers": fold_transformers,
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "drop_cols": sorted(drop_cols),
        "add_entity_te": bool(args.add_entity_te),
        "fold_indices": run_folds,
        "id2label": ID2LABEL,
        "seed": SEED,
        "cv_score": overall_f1,
        "cv_logloss": mean_ll,
        "fold_scores": fold_scores,
    }
    save_pickle(bundle, model_path)
    np.save(oof_path, oof_probs)

    with timer("Test Set 5-Fold Inference"):
        test_probs = predict_from_artifact(
            model_path,
            te_pq,
            folds=folds,
            y_true=y_true,
            tr_pq=tr_pq,
        )
    np.save(test_pred_path, test_probs)
    print(f"\n[SAVED] Model bundle -> {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[SAVED] OOF probs    -> {oof_path}")
    print(f"[SAVED] Test probs   -> {test_pred_path}")

    if args.verify_reload:
        with timer("Verify artifact reload & inference consistency"):
            reloaded_probs = predict_from_artifact(
                model_path, te_pq, folds=folds, y_true=y_true, tr_pq=tr_pq
            )
            max_abs_diff = float(np.max(np.abs(reloaded_probs - test_probs)))
            print(f"  Reload vs In-Memory Test Probs max_abs_diff = {max_abs_diff:.2e}")
            assert max_abs_diff < 1e-6, f"Artifact reload mismatch: {max_abs_diff}"

    test_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=[ID_COL])[ID_COL].to_list()
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    pred_ids = np.argmax(test_probs, axis=1)
    pred_labels = [ID2LABEL[int(i)] for i in pred_ids]
    sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: pred_labels})
    if not (sub_df[ID_COL].values == sample_sub[ID_COL].values).all():
        sub_df = sample_sub[[ID_COL]].merge(sub_df, on=ID_COL, how="left")

    validate_submission(sub_df, sample_sub, valid_labels=TARGET_CLASSES)
    sub_df.to_csv(sub_path, index=False)
    print(f"[SAVED] Submission CSV -> {sub_path} ({len(sub_df):,d} rows)")


if __name__ == "__main__":
    main()
