"""Memory-Safe 5-Fold XGBoost Trainer (Depth-Wise Hist) with QuantileDMatrix & Repro Audit."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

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
from task_1.src.entity_features import build_or_load_fold_entity_features
from task_1.src.features import (
    DECOY_AND_NOISE_COLS,
    HIGH_VAR_NOMINAL_CATS,
    InFoldFeatureTransformer,
    prepare_feature_parquets,
)
from task_1.src.optimize_f1 import fit_macro_f1_multipliers


def _prep_xgb_matrix(x: np.ndarray, n_num: int) -> np.ndarray:
    """Convert negative categorical missing/unseen codes (-1/-2) to NaN for XGBoost enable_categorical."""
    if x.shape[1] > n_num:
        cat_view = x[:, n_num:]
        cat_view[cat_view < 0] = np.nan
    return x


def predict_from_artifact(
    artifact_path: Path,
    test_parquet_path: Path,
    folds: np.ndarray,
    y_true: np.ndarray,
    tr_pq: Path,
) -> np.ndarray:
    """Load saved XGBoost pickle bundle and run deterministic 5-fold ensemble inference."""
    bundle = load_pickle(artifact_path)
    models = bundle["models"]
    transformers = bundle["transformers"]
    drop_cols = set(bundle["drop_cols"])
    feature_types = bundle["feature_types"]
    n_num = len(bundle["num_cols"])
    fold_indices = bundle["fold_indices"]

    base_test_pl = pl.read_parquet(test_parquet_path)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for f_idx, booster, transformer in zip(fold_indices, models, transformers):
        _, _, te_ent = build_or_load_fold_entity_features(
            f_idx, folds, y_true, tr_pq, test_parquet_path, use_cache=True
        )
        cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
        del te_ent
        x_te = _prep_xgb_matrix(transformer.transform(cur_te_pl), n_num)
        del cur_te_pl

        dte = xgb.DMatrix(x_te, feature_types=feature_types, enable_categorical=True)
        del x_te
        probs = booster.predict(dte, iteration_range=(0, booster.best_iteration + 1)).astype(np.float32)
        del dte
        test_probs += probs / len(models)
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Memory-Safe 5-Fold XGBoost Trainer for Task 1")
    parser.add_argument("--exp-name", type=str, default="v06_entity")
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=0.09)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-bin", type=int, default=128)
    parser.add_argument("--colsample-bytree", type=float, default=0.45)
    parser.add_argument("--subsample", type=float, default=0.80)
    parser.add_argument("--min-child-weight", type=float, default=50.0)
    parser.add_argument("--reg-alpha", type=float, default=1.0)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--early-stopping", type=int, default=35)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--fold-only", type=int, default=-1)
    parser.add_argument("--verify-reload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)
    print("=" * 80)
    print(
        f"TASK 1 XGBOOST TRAINER | exp={args.exp_name} | max_depth={args.max_depth} "
        f"| lr={args.learning_rate} | colsample={args.colsample_bytree} | max_bin={args.max_bin}"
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
    n_num = len(num_cols)
    feature_names = num_cols + cat_cols
    feature_types = ["q"] * n_num + ["c"] * len(cat_cols)
    select_base_cols = [c for c in (base_num_cols + base_cat_cols) if c not in drop_cols]

    print(f"  Active features: {len(feature_names)} (Num={n_num}, Cat={len(cat_cols)})")

    n_train = len(y_true)
    oof_probs = np.zeros((n_train, NUM_CLASSES), dtype=np.float32)
    fold_models: list[xgb.Booster] = []
    fold_transformers: list[InFoldFeatureTransformer] = []
    fold_scores: list[float] = []
    fold_logloss: list[float] = []
    unseen_cust_mask = np.zeros(n_train, dtype=bool)
    run_folds = [args.fold_only] if args.fold_only >= 0 else list(range(N_FOLDS))

    with timer(f"XGBoost Training ({args.exp_name})"):
        for fold_idx in run_folds:
            tr_idx = np.where(folds != fold_idx)[0]
            va_idx = np.where(folds == fold_idx)[0]

            tr_cust_set = set(customer_ids[tr_idx])
            va_unseen = np.array([c not in tr_cust_set for c in customer_ids[va_idx]], dtype=bool)
            unseen_cust_mask[va_idx] = va_unseen

            tr_ent, va_ent, _ = build_or_load_fold_entity_features(
                fold_idx, folds, y_true, tr_pq, te_pq, use_cache=True
            )
            fold_lf = pl.DataFrame({"_fold": folds}).lazy()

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
            x_tr = _prep_xgb_matrix(transformer.fit_transform(tr_pl), n_num)
            del tr_pl
            gc.collect()

            dtrain = xgb.QuantileDMatrix(
                x_tr,
                label=y_true[tr_idx],
                max_bin=args.max_bin,
                feature_types=feature_types,
                enable_categorical=True,
                nthread=args.n_jobs,
            )
            del x_tr
            gc.collect()

            va_pl = (
                pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal")
                .filter(pl.col("_fold") == fold_idx)
                .drop("_fold")
                .collect()
            )
            va_pl = pl.concat([va_pl, va_ent], how="horizontal")
            del va_ent
            gc.collect()

            x_va = _prep_xgb_matrix(transformer.transform(va_pl), n_num)
            del va_pl
            gc.collect()

            dval = xgb.QuantileDMatrix(
                x_va,
                label=y_true[va_idx],
                ref=dtrain,
                max_bin=args.max_bin,
                feature_types=feature_types,
                enable_categorical=True,
                nthread=args.n_jobs,
            )
            del x_va
            gc.collect()

            params = {
                "objective": "multi:softprob",
                "num_class": NUM_CLASSES,
                "eval_metric": "mlogloss",
                "tree_method": "hist",
                "max_depth": args.max_depth,
                "max_bin": args.max_bin,
                "learning_rate": args.learning_rate,
                "subsample": args.subsample,
                "colsample_bytree": args.colsample_bytree,
                "min_child_weight": args.min_child_weight,
                "reg_alpha": args.reg_alpha,
                "reg_lambda": args.reg_lambda,
                "nthread": args.n_jobs,
                "seed": SEED + fold_idx,
            }

            evals_result: dict = {}
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=args.n_estimators,
                evals=[(dval, "valid_0")],
                early_stopping_rounds=args.early_stopping,
                evals_result=evals_result,
                verbose_eval=100,
            )

            va_probs = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1)).astype(np.float32)
            del dtrain, dval
            gc.collect()

            oof_probs[va_idx] = va_probs
            va_preds = np.argmax(va_probs, axis=1)
            y_va = y_true[va_idx]
            fold_f1 = compute_macro_f1(y_va, va_preds)
            unseen_f1 = compute_macro_f1(y_va[va_unseen], va_preds[va_unseen])
            best_ll = float(evals_result["valid_0"]["mlogloss"][booster.best_iteration])
            fold_scores.append(fold_f1)
            fold_logloss.append(best_ll)

            print(
                f"  [Fold {fold_idx}] best_iter={booster.best_iteration:4d} | "
                f"LogLoss={best_ll:.5f} | Macro F1={fold_f1:.5f} | Unseen-Cust F1={unseen_f1:.5f}"
            )

            fold_models.append(booster)
            fold_transformers.append(transformer)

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
    print(f"XGB OOF LogLoss (Mean)             : {mean_ll:.5f}")
    print(f"XGB OOF Macro F1 (Overall)         : {overall_f1:.5f}")
    print(f"XGB Fold Macro F1 (Mean ± Std)     : {mean_f1:.5f} ± {std_f1:.5f}")
    print(f"XGB OOF Macro F1 (Unseen Customers): {unseen_overall_f1:.5f}")
    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        print(f"  - {cls_name:22s}: F1={per_class[cls_name]:.5f}")

    model_path = MODELS_DIR / f"xgb_{args.exp_name}.pkl"
    oof_path = OOF_DIR / f"oof_xgb_{args.exp_name}.npy"
    test_pred_path = PREDS_DIR / f"test_xgb_{args.exp_name}.npy"

    bundle = {
        "models": fold_models,
        "transformers": fold_transformers,
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "drop_cols": sorted(drop_cols),
        "feature_types": feature_types,
        "fold_indices": run_folds,
        "id2label": ID2LABEL,
        "seed": SEED,
        "cv_score": overall_f1,
        "cv_logloss": mean_ll,
        "fold_scores": fold_scores,
    }
    save_pickle(bundle, model_path)
    np.save(oof_path, oof_probs)

    with timer("XGBoost Test Set 5-Fold Inference"):
        test_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
    np.save(test_pred_path, test_probs)
    print(f"\n[SAVED] Model bundle -> {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[SAVED] OOF probs    -> {oof_path}")
    print(f"[SAVED] Test probs   -> {test_pred_path}")

    if args.verify_reload:
        with timer("Verify XGBoost reload consistency"):
            reloaded_probs = predict_from_artifact(model_path, te_pq, folds, y_true, tr_pq)
            max_abs_diff = float(np.max(np.abs(reloaded_probs - test_probs)))
            print(f"  Reload vs In-Memory Test Probs max_abs_diff = {max_abs_diff:.2e}")
            assert max_abs_diff < 1e-6, f"Artifact reload mismatch: {max_abs_diff}"


if __name__ == "__main__":
    main()
