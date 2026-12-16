"""Phase 3 & 4: OOF Correlation Audit, Nested CV Ensembling & Macro F1 Post-Processing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.metrics import compute_macro_f1, compute_per_class_f1, validate_submission
from shared.seeding import seed_everything
from shared.utils import save_pickle, timer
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
from task_1.src.optimize_f1 import fit_macro_f1_multipliers


def _multiclass_logloss(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return float(-np.mean(np.log(p)))


def _fit_simplex_weights(oof_list: list[np.ndarray], y_true: np.ndarray, use_log: bool = False) -> np.ndarray:
    """Optimize non-negative weights summing to 1 minimizing multiclass logloss."""
    m = len(oof_list)
    if use_log:
        mats = [np.log(np.clip(p, 1e-6, 1.0)) for p in oof_list]
    else:
        mats = oof_list

    def obj(logits: np.ndarray) -> float:
        exps = np.exp(logits - np.max(logits))
        w = exps / np.sum(exps)
        blend = np.zeros_like(mats[0], dtype=np.float64)
        for wi, mat in zip(w, mats):
            blend += wi * mat
        if use_log:
            blend = blend - np.max(blend, axis=1, keepdims=True)
            eb = np.exp(blend)
            probs = eb / np.sum(eb, axis=1, keepdims=True)
        else:
            probs = blend
        return _multiclass_logloss(probs, y_true)

    res = minimize(obj, np.zeros(m), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4})
    exps = np.exp(res.x - np.max(res.x))
    return exps / np.sum(exps)


def _apply_blend(mats: list[np.ndarray], w: np.ndarray, use_log: bool = False) -> np.ndarray:
    blend = np.zeros_like(mats[0], dtype=np.float64)
    for wi, mat in zip(w, mats):
        src = np.log(np.clip(mat, 1e-6, 1.0)) if use_log else mat
        blend += wi * src
    if use_log:
        blend = blend - np.max(blend, axis=1, keepdims=True)
        eb = np.exp(blend)
        blend = eb / np.sum(eb, axis=1, keepdims=True)
    return blend.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Family OOF Ensembling & Post-Processing for Task 1")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model identifiers matching oof_<id>.npy and test_<id>.npy (e.g. lgb_v05_entity_v2 xgb_v06_entity cat_v07_entity nn_v08_resnet)",
    )
    parser.add_argument("--out-name", type=str, default="ens_v01")
    parser.add_argument("--save-sub", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)

    folds_pl = pl.read_parquet(FOLDS_PATH)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    del folds_pl

    model_ids = args.models
    oof_list = [np.load(OOF_DIR / f"oof_{m}.npy") for m in model_ids]
    test_list = [np.load(PREDS_DIR / f"test_{m}.npy") for m in model_ids]

    print("=" * 80)
    print(f"TASK 1 PHASE 3/4: MULTI-FAMILY ENSEMBLE ({len(model_ids)} models)")
    print("=" * 80)

    # 1. Individual Model Performance Summary
    print("\n[1] INDIVIDUAL MODEL SUMMARY")
    best_single_opt = 0.0
    for m_id, oof_p in zip(model_ids, oof_list):
        ll = _multiclass_logloss(oof_p, y_true)
        raw_f1 = compute_macro_f1(y_true, np.argmax(oof_p, axis=1))
        # Quick 5-fold nested opt
        nested_preds = np.zeros(len(y_true), dtype=np.int64)
        for f in range(N_FOLDS):
            w_f = fit_macro_f1_multipliers(oof_p[folds != f], y_true[folds != f])
            nested_preds[folds == f] = np.argmax(oof_p[folds == f] * w_f[None, :], axis=1)
        opt_f1 = compute_macro_f1(y_true, nested_preds)
        best_single_opt = max(best_single_opt, opt_f1)
        print(f"  - {m_id:24s} | LogLoss={ll:.5f} | Raw F1={raw_f1:.5f} | Nested Opt F1={opt_f1:.5f}")

    # 2. OOF Probability Correlation Matrix & Argmax Agreement
    print("\n[2] OOF PROBABILITY CORRELATION MATRIX (Pairwise Diversity)")
    flat_oofs = [p.ravel() for p in oof_list]
    corr_mat = np.corrcoef(flat_oofs)
    header = f"{'MODEL':24s} | " + " | ".join(f"{m[:10]:10s}" for m in model_ids)
    print(header)
    for i, m_id in enumerate(model_ids):
        row_str = " | ".join(f"{corr_mat[i, j]:10.5f}" for j in range(len(model_ids)))
        print(f"{m_id:24s} | {row_str}")

    # 3. Nested 5-Fold Comparison of Ensemble Strategies
    print("\n[3] NESTED 5-FOLD ENSEMBLE STRATEGY COMPARISON")
    ens_candidates: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # A. Weighted Probability Blend
    prob_oof = np.zeros_like(oof_list[0], dtype=np.float32)
    prob_ws = []
    # B. Log-Odds / Geometric Blend
    log_oof = np.zeros_like(oof_list[0], dtype=np.float32)
    log_ws = []
    # C. Regularized LogisticRegression Stacker (on log-probs)
    stack_oof = np.zeros_like(oof_list[0], dtype=np.float32)
    stack_test = np.zeros_like(test_list[0], dtype=np.float32)

    X_stack_oof = np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in oof_list]).astype(np.float32)
    X_stack_test = np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in test_list]).astype(np.float32)

    with timer("Nested CV for Weighted Prob, Log-Odds, and Meta-Stacker"):
        for f in range(N_FOLDS):
            tr_m = folds != f
            va_m = folds == f

            # Subsample 250k from tr_m for fast Nelder-Mead weight search
            rng = np.random.default_rng(SEED + f)
            tr_idx = np.where(tr_m)[0]
            sub_idx = rng.choice(tr_idx, size=min(250_000, len(tr_idx)), replace=False)

            w_p = _fit_simplex_weights([p[sub_idx] for p in oof_list], y_true[sub_idx], use_log=False)
            prob_ws.append(w_p)
            prob_oof[va_m] = _apply_blend([p[va_m] for p in oof_list], w_p, use_log=False)

            w_l = _fit_simplex_weights([p[sub_idx] for p in oof_list], y_true[sub_idx], use_log=True)
            log_ws.append(w_l)
            log_oof[va_m] = _apply_blend([p[va_m] for p in oof_list], w_l, use_log=True)

            meta = LogisticRegression(C=0.2, max_iter=300, random_state=SEED + f)
            meta.fit(X_stack_oof[sub_idx], y_true[sub_idx])
            stack_oof[va_m] = meta.predict_proba(X_stack_oof[va_m]).astype(np.float32)
            stack_test += meta.predict_proba(X_stack_test).astype(np.float32) / N_FOLDS

    mean_wp = np.mean(prob_ws, axis=0)
    mean_wl = np.mean(log_ws, axis=0)
    ens_candidates["prob_blend"] = (prob_oof, _apply_blend(test_list, mean_wp, use_log=False))
    ens_candidates["log_blend"] = (log_oof, _apply_blend(test_list, mean_wl, use_log=True))
    ens_candidates["meta_logreg"] = (stack_oof, stack_test)

    print(f"  Mean Prob Blend Weights: {dict(zip(model_ids, np.round(mean_wp, 4).tolist()))}")
    print(f"  Mean Log  Blend Weights: {dict(zip(model_ids, np.round(mean_wl, 4).tolist()))}")

    best_name = ""
    best_nested_f1 = -1.0
    best_mults = None
    best_oof_ens = None
    best_test_ens = None
    best_fold_f1s = None

    for name, (e_oof, e_test) in ens_candidates.items():
        ll = _multiclass_logloss(e_oof, y_true)
        raw_f1 = compute_macro_f1(y_true, np.argmax(e_oof, axis=1))
        nested_preds = np.zeros(len(y_true), dtype=np.int64)
        fold_f1s = []
        fold_ws = []
        for f in range(N_FOLDS):
            w_f = fit_macro_f1_multipliers(e_oof[folds != f], y_true[folds != f])
            fold_ws.append(w_f)
            va_pred = np.argmax(e_oof[folds == f] * w_f[None, :], axis=1)
            nested_preds[folds == f] = va_pred
            fold_f1s.append(compute_macro_f1(y_true[folds == f], va_pred))
        opt_f1 = compute_macro_f1(y_true, nested_preds)
        print(
            f"  - {name:14s} | LogLoss={ll:.5f} | Raw F1={raw_f1:.5f} | "
            f"Nested Opt F1={opt_f1:.5f} ({np.mean(fold_f1s):.5f}±{np.std(fold_f1s):.5f}) "
            f"| vs Best Single: {opt_f1 - best_single_opt:+.5f}"
        )
        if opt_f1 > best_nested_f1:
            best_nested_f1 = opt_f1
            best_name = name
            best_mults = np.mean(fold_ws, axis=0)
            best_oof_ens = e_oof
            best_test_ens = e_test
            best_fold_f1s = fold_f1s

    assert best_oof_ens is not None and best_test_ens is not None and best_mults is not None
    print("\n" + "-" * 80)
    print(f"WINNING ENSEMBLE: {best_name} | Nested OOF Macro F1 = {best_nested_f1:.5f} (+{best_nested_f1 - best_single_opt:.5f} over best single)")
    final_preds_oof = np.argmax(best_oof_ens * best_mults[None, :], axis=1)
    per_cls = compute_per_class_f1(y_true, final_preds_oof, TARGET_CLASSES)
    for c_name, score in per_cls.items():
        print(f"  - {c_name:22s}: F1={score:.5f}")

    # Persist Ensemble Artifacts
    np.save(OOF_DIR / f"oof_{args.out_name}.npy", best_oof_ens)
    np.save(PREDS_DIR / f"test_{args.out_name}.npy", best_test_ens)
    save_pickle(
        {
            "method": best_name,
            "model_ids": model_ids,
            "prob_weights": mean_wp,
            "log_weights": mean_wl,
            "multipliers": best_mults,
            "nested_f1": best_nested_f1,
            "fold_f1s": best_fold_f1s,
        },
        MODELS_DIR / f"ensemble_{args.out_name}.pkl",
    )

    if args.save_sub:
        test_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=[ID_COL])[ID_COL].to_list()
        sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
        pred_ids = np.argmax(best_test_ens * best_mults[None, :], axis=1)
        pred_labels = [ID2LABEL[int(i)] for i in pred_ids]
        sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: pred_labels})
        if not (sub_df[ID_COL].values == sample_sub[ID_COL].values).all():
            sub_df = sample_sub[[ID_COL]].merge(sub_df, on=ID_COL, how="left")
        validate_submission(sub_df, sample_sub, valid_labels=TARGET_CLASSES)
        sub_out = PREDS_DIR / f"sub_{args.out_name}.csv"
        sub_df.to_csv(sub_out, index=False)
        print(f"\n[SAVED] Ensemble Submission -> {sub_out} ({len(sub_df):,d} rows)")
        for i, c in enumerate(TARGET_CLASSES):
            tr_p = (y_true == i).mean() * 100.0
            te_p = (sub_df[TARGET_COL] == c).mean() * 100.0
            print(f"  - {c:22s}: train={tr_p:6.2f}% | test_pred={te_p:6.2f}%")


if __name__ == "__main__":
    main()
