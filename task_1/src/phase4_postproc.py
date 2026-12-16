"""Phase 4: Nested CV Post-Processing Refinement & Final Submission Selection."""

from __future__ import annotations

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
from shared.utils import load_pickle, save_pickle, timer
from task_1.src.config import (
    FOLDS_PATH,
    ID2LABEL,
    ID_COL,
    MODELS_DIR,
    N_FOLDS,
    OOF_DIR,
    PREDS_DIR,
    SAMPLE_SUB_PATH,
    SEED,
    TARGET_CLASSES,
    TARGET_COL,
    TEST_DIR,
)
from task_1.src.optimize_f1 import fit_macro_f1_multipliers


def eval_nested_postproc(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    n_iters: int = 12,
    n_grid: int = 400,
    power_alpha: float = 1.0,
) -> tuple[float, list[float], np.ndarray, np.ndarray]:
    """Evaluate strict nested 5-fold multiplier optimization on power-calibrated probs."""
    probs_cal = oof_probs.astype(np.float64) ** power_alpha
    probs_cal /= np.sum(probs_cal, axis=1, keepdims=True)

    nested_preds = np.zeros(len(y_true), dtype=np.int64)
    fold_f1s = []
    fold_ws = []
    for f in range(N_FOLDS):
        w_f = fit_macro_f1_multipliers(probs_cal[folds != f], y_true[folds != f], n_iters=n_iters, n_grid=n_grid)
        fold_ws.append(w_f)
        va_pred = np.argmax(probs_cal[folds == f] * w_f[None, :], axis=1)
        nested_preds[folds == f] = va_pred
        fold_f1s.append(compute_macro_f1(y_true[folds == f], va_pred))

    overall = compute_macro_f1(y_true, nested_preds)
    return overall, fold_f1s, np.mean(fold_ws, axis=0), nested_preds


def main() -> None:
    seed_everything(SEED)
    folds_pl = pl.read_parquet(FOLDS_PATH)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    del folds_pl

    # Load all 5 diverse family predictions
    model_ids = ["lgb_v05_entity_v2", "lgb_v09_lgb_et", "xgb_v06_entity", "cat_v07_entity", "nn_v08_resnet"]
    oofs = [np.load(OOF_DIR / f"oof_{m}.npy") for m in model_ids]
    tests = [np.load(PREDS_DIR / f"test_{m}.npy") for m in model_ids]

    ens_bundle = load_pickle(MODELS_DIR / "ensemble_ens_v03_4fam.pkl")
    oof_log = np.load(OOF_DIR / "oof_ens_v03_4fam.npy")
    test_log = np.load(PREDS_DIR / "test_ens_v03_4fam.npy")

    # Build Nested Meta-LogReg OOF + Test
    X_oof = np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in oofs]).astype(np.float32)
    X_test = np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in tests]).astype(np.float32)
    oof_meta = np.zeros_like(oof_log, dtype=np.float32)
    test_meta = np.zeros_like(test_log, dtype=np.float32)
    meta_models = []
    for f in range(N_FOLDS):
        rng = np.random.default_rng(SEED + f)
        tr_idx = np.where(folds != f)[0]
        sub_idx = rng.choice(tr_idx, size=min(250_000, len(tr_idx)), replace=False)
        meta = LogisticRegression(C=0.2, max_iter=300, random_state=SEED + f)
        meta.fit(X_oof[sub_idx], y_true[sub_idx])
        oof_meta[folds == f] = meta.predict_proba(X_oof[folds == f]).astype(np.float32)
        test_meta += meta.predict_proba(X_test).astype(np.float32) / N_FOLDS
        meta_models.append(meta)

    oof_hybrid = 0.5 * oof_log + 0.5 * oof_meta
    test_hybrid = 0.5 * test_log + 0.5 * test_meta

    print("=" * 80)
    print("TASK 1 PHASE 4: POST-PROCESSING REFINEMENT & FINAL SUBMISSION SELECTION")
    print("=" * 80)

    candidates = [
        ("log_blend_base (400-grid)", oof_log, test_log, 1.0),
        ("log_blend_temp0.85", oof_log, test_log, 0.85),
        ("log_blend_temp1.15", oof_log, test_log, 1.15),
        ("hybrid_log_meta (50/50)", oof_hybrid, test_hybrid, 1.0),
        ("meta_logreg_only", oof_meta, test_meta, 1.0),
    ]

    best_tag = ""
    best_score = -1.0
    best_payload = None

    with timer("Evaluating Nested CV Post-Processing Candidates"):
        for tag, o_p, t_p, alpha in candidates:
            score, f1s, mean_w, preds = eval_nested_postproc(
                o_p, y_true, folds, n_iters=12, n_grid=400, power_alpha=alpha
            )
            print(
                f"  - {tag:28s}: Nested OOF={score:.5f} ({np.mean(f1s):.5f}±{np.std(f1s):.5f}) "
                f"| w={np.round(mean_w, 3).tolist()}"
            )
            if score > best_score:
                best_score = score
                best_tag = tag
                best_payload = (o_p, t_p, alpha, mean_w, f1s, preds)

    assert best_payload is not None
    o_best, t_best, alpha_best, w_best, f1s_best, preds_best = best_payload
    print(f"\n[BEST CHAMPION] {best_tag} | Nested OOF Macro F1 = {best_score:.5f}")
    per_cls = compute_per_class_f1(y_true, preds_best, TARGET_CLASSES)
    for c_name, sc in per_cls.items():
        print(f"  - {c_name:22s}: F1={sc:.5f}")

    # Save refined champion + strategic hedge (meta_logreg_only)
    test_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=[ID_COL])[ID_COL].to_list()
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)

    def _export_sub(probs: np.ndarray, alpha: float, w: np.ndarray, fname: str) -> None:
        p_cal = (probs.astype(np.float64) ** alpha)
        p_cal /= np.sum(p_cal, axis=1, keepdims=True)
        pred_ids = np.argmax(p_cal * w[None, :], axis=1)
        labels = [ID2LABEL[int(i)] for i in pred_ids]
        sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: labels})
        if not (sub_df[ID_COL].values == sample_sub[ID_COL].values).all():
            sub_df = sample_sub[[ID_COL]].merge(sub_df, on=ID_COL, how="left")
        validate_submission(sub_df, sample_sub, valid_labels=TARGET_CLASSES)
        out_p = PREDS_DIR / fname
        sub_df.to_csv(out_p, index=False)
        print(f"[SAVED] {out_p} ({len(sub_df):,d} rows)")

    # Champion A
    _export_sub(t_best, alpha_best, w_best, "sub_final_A_champion.csv")
    save_pickle(
        {
            "tag": best_tag,
            "model_ids": model_ids,
            "log_weights": ens_bundle["log_weights"],
            "meta_models": meta_models,
            "power_alpha": alpha_best,
            "multipliers": w_best,
            "nested_f1": best_score,
            "fold_f1s": f1s_best,
        },
        MODELS_DIR / "final_champion_A.pkl",
    )

    # Strategic Hedge B: meta_logreg_only (lowest LogLoss 0.78580, highest raw F1 0.61536, calibrated per-class meta weights)
    m_score, m_f1s, m_w, _ = eval_nested_postproc(oof_meta, y_true, folds, n_iters=12, n_grid=400, power_alpha=1.0)
    _export_sub(test_meta, 1.0, m_w, "sub_final_B_meta_hedge.csv")
    save_pickle(
        {
            "tag": "meta_logreg_only",
            "model_ids": model_ids,
            "meta_models": meta_models,
            "power_alpha": 1.0,
            "multipliers": m_w,
            "nested_f1": m_score,
            "fold_f1s": m_f1s,
        },
        MODELS_DIR / "final_hedge_B.pkl",
    )

    # Compare agreement between Champion A and Hedge B
    sub_a = pd.read_csv(PREDS_DIR / "sub_final_A_champion.csv")
    sub_b = pd.read_csv(PREDS_DIR / "sub_final_B_meta_hedge.csv")
    agree = (sub_a[TARGET_COL].values == sub_b[TARGET_COL].values).mean() * 100.0
    print(f"\nAgreement between Champion A and Hedge B: {agree:.2f}%")


if __name__ == "__main__":
    main()
