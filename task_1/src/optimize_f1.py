"""Leak-Free Nested Out-of-Fold Macro F1 Class Multiplier Optimizer & Error Analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import confusion_matrix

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


def _macro_f1_from_counts(tp: np.ndarray, fp: np.ndarray, support: np.ndarray) -> float:
    denom = 2.0 * tp + fp + (support - tp)
    f1 = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    return float(np.mean(f1))


def fit_macro_f1_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_iters: int = 8,
    n_grid: int = 200,
) -> np.ndarray:
    """Exact fast coordinate ascent on class multipliers w_k for Macro F1.

    For each class k, fixing w_{-k}, evaluates n_grid candidate thresholds across
    the empirical ratio distribution other_max / probs[:, k] using cumulative counts.
    """
    n_classes = probs.shape[1]
    support = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    # Initialize inverse-prior-tempered multipliers as strong starting point
    priors = support / len(y_true)
    w = (1.0 / np.maximum(priors, 1e-6)) ** 0.35
    w = w / w[0]

    best_global_w = w.copy()
    best_global_f1 = compute_macro_f1(y_true, np.argmax(probs * w, axis=1))

    for _ in range(n_iters):
        improved = False
        for k in range(n_classes):
            scaled = probs * w[None, :]
            # Find best class & score excluding k
            scaled_other = scaled.copy()
            scaled_other[:, k] = -1.0
            other_cls = np.argmax(scaled_other, axis=1)
            other_val = scaled_other[np.arange(len(y_true)), other_cls]

            pk = np.maximum(probs[:, k], 1e-12)
            ratios = other_val / pk

            # Sort ascending by threshold ratio; sample flips to k when w_k > ratio
            order = np.argsort(ratios, kind="mergesort")
            sorted_ratios = ratios[order]
            sorted_y = y_true[order]
            sorted_other = other_cls[order]

            # Initial state (w_k = 0 -> all samples predicted as other_cls)
            tp = np.zeros(n_classes, dtype=np.float64)
            fp = np.zeros(n_classes, dtype=np.float64)
            for c in range(n_classes):
                pred_c = sorted_other == c
                true_c = sorted_y == c
                tp[c] = np.sum(pred_c & true_c)
                fp[c] = np.sum(pred_c & (~true_c))

            # Delta per sample if flipped from sorted_other to k
            y_is_k = (sorted_y == k).astype(np.float64)
            y_is_other = (sorted_y == sorted_other).astype(np.float64)

            # Cumulative changes across prefixes
            cum_tp_k = np.cumsum(y_is_k)
            cum_fp_k = np.cumsum(1.0 - y_is_k)

            # For other classes c != k, accumulate decrements via bincount at grid indices
            cand_positions = np.unique(
                np.linspace(0, len(sorted_ratios), num=n_grid + 1, dtype=int)
            )
            # Also include the position corresponding to current w[k]
            cur_pos = int(np.searchsorted(sorted_ratios, w[k], side="left"))
            cand_positions = np.unique(np.append(cand_positions, cur_pos))

            best_k_f1 = -1.0
            best_k_w = w[k]

            # Evaluate fast using cumulative bincount updates between consecutive grid points
            cur_tp = tp.copy()
            cur_fp = fp.copy()
            prev_pos = 0
            for pos in cand_positions:
                if pos > prev_pos:
                    sl_other = sorted_other[prev_pos:pos]
                    sl_y_is_other = y_is_other[prev_pos:pos]
                    cur_tp -= np.bincount(sl_other, weights=sl_y_is_other, minlength=n_classes)
                    cur_fp -= np.bincount(sl_other, weights=1.0 - sl_y_is_other, minlength=n_classes)
                    cur_tp[k] = cum_tp_k[pos - 1]
                    cur_fp[k] = cum_fp_k[pos - 1]
                    prev_pos = pos

                score = _macro_f1_from_counts(cur_tp, cur_fp, support)
                if score > best_k_f1:
                    best_k_f1 = score
                    if pos == 0:
                        best_k_w = max(sorted_ratios[0] * 0.5, 1e-4)
                    elif pos >= len(sorted_ratios):
                        best_k_w = sorted_ratios[-1] * 1.1 + 1e-4
                    else:
                        best_k_w = 0.5 * (sorted_ratios[pos - 1] + sorted_ratios[pos])

            if best_k_f1 > best_global_f1 + 1e-6:
                w[k] = best_k_w
                w = w / w[0]
                best_global_f1 = compute_macro_f1(y_true, np.argmax(probs * w, axis=1))
                best_global_w = w.copy()
                improved = True

        if not improved:
            break

    return best_global_w


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested OOF Macro F1 Multiplier Optimizer & Error Analysis")
    parser.add_argument("--exp-name", type=str, default="v03_relational")
    parser.add_argument("--model-prefix", type=str, default="lgb")
    parser.add_argument("--save-sub", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)

    oof_path = OOF_DIR / f"oof_{args.model_prefix}_{args.exp_name}.npy"
    test_path = PREDS_DIR / f"test_{args.model_prefix}_{args.exp_name}.npy"

    folds_pl = pl.read_parquet(FOLDS_PATH)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()

    oof_probs = np.load(oof_path)
    raw_preds = np.argmax(oof_probs, axis=1)
    raw_f1 = compute_macro_f1(y_true, raw_preds)

    print("=" * 80)
    print(f"NESTED OOF MACRO F1 MULTIPLIER OPTIMIZATION | {args.model_prefix}_{args.exp_name}")
    print("=" * 80)
    print(f"Raw Argmax OOF Macro F1: {raw_f1:.5f}")

    # Nested 5-fold multiplier optimization (fit strictly on 4 folds, evaluate on held-out fold)
    nested_preds = np.zeros(len(y_true), dtype=np.int64)
    fold_multipliers = []
    fold_raw_f1s = []
    fold_opt_f1s = []

    with timer("Nested 5-Fold Multiplier Search"):
        for f in range(N_FOLDS):
            tr_mask = folds != f
            va_mask = folds == f
            w_fold = fit_macro_f1_multipliers(oof_probs[tr_mask], y_true[tr_mask])
            fold_multipliers.append(w_fold)

            va_raw = np.argmax(oof_probs[va_mask], axis=1)
            va_opt = np.argmax(oof_probs[va_mask] * w_fold[None, :], axis=1)
            nested_preds[va_mask] = va_opt

            f_raw = compute_macro_f1(y_true[va_mask], va_raw)
            f_opt = compute_macro_f1(y_true[va_mask], va_opt)
            fold_raw_f1s.append(f_raw)
            fold_opt_f1s.append(f_opt)
            print(f"  [Fold {f}] Raw F1={f_raw:.5f} -> Nested Opt F1={f_opt:.5f} (+{f_opt - f_raw:.5f})")

    nested_f1 = compute_macro_f1(y_true, nested_preds)
    mean_w = np.mean(fold_multipliers, axis=0)
    std_w = np.std(fold_multipliers, axis=0)

    print("\n" + "-" * 80)
    print(f"Nested OOF Macro F1 : {nested_f1:.5f} (Delta vs Raw Argmax: +{nested_f1 - raw_f1:.5f})")
    print(f"Fold Mean ± Std     : {np.mean(fold_opt_f1s):.5f} ± {np.std(fold_opt_f1s):.5f}")

    print("\nLearned Class Multipliers (Mean ± Std across 5 outer folds):")
    per_cls_raw = compute_per_class_f1(y_true, raw_preds, TARGET_CLASSES)
    per_cls_opt = compute_per_class_f1(y_true, nested_preds, TARGET_CLASSES)
    for idx, name in enumerate(TARGET_CLASSES):
        true_pct = (y_true == idx).mean() * 100.0
        opt_pct = (nested_preds == idx).mean() * 100.0
        print(
            f"  - {name:22s}: w={mean_w[idx]:5.3f}±{std_w[idx]:4.3f} | "
            f"F1: {per_cls_raw[name]:.5f} -> {per_cls_opt[name]:.5f} "
            f"(true={true_pct:5.2f}%, pred={opt_pct:5.2f}%)"
        )

    # Normalized Confusion Matrix (row-normalized = Recall per class)
    cm = confusion_matrix(y_true, nested_preds, normalize="true") * 100.0
    print("\nRow-Normalized Confusion Matrix (%) [rows=True, cols=Pred]:")
    short = [c[:8] for c in TARGET_CLASSES]
    print(f"{'TRUE \\ PRED':22s} | " + " | ".join(f"{s:8s}" for s in short))
    for i, name in enumerate(TARGET_CLASSES):
        print(f"{name:22s} | " + " | ".join(f"{cm[i, j]:7.2f}%" for j in range(NUM_CLASSES)))

    # Worst 5% Error Analysis (highest true-class cross-entropy loss)
    p_true = np.clip(oof_probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    sample_loss = -np.log(p_true)
    err_thresh = np.quantile(sample_loss, 0.95)
    worst_mask = sample_loss >= err_thresh
    print(f"\nWorst 5% Error Analysis (loss >= {err_thresh:.3f}, n={worst_mask.sum():,d}):")
    for idx, name in enumerate(TARGET_CLASSES):
        share_in_worst = (y_true[worst_mask] == idx).mean() * 100.0
        overall_share = (y_true == idx).mean() * 100.0
        print(f"  - {name:22s}: worst_5%_share={share_in_worst:5.2f}% (overall={overall_share:5.2f}%)")

    # Save multipliers artifact
    mult_path = MODELS_DIR / f"multipliers_{args.model_prefix}_{args.exp_name}.pkl"
    save_pickle({"mean_multipliers": mean_w, "fold_multipliers": fold_multipliers, "nested_f1": nested_f1}, mult_path)
    print(f"\n[SAVED] Multipliers -> {mult_path}")

    if args.save_sub:
        test_probs = np.load(test_path)
        test_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=[ID_COL])[ID_COL].to_list()
        sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
        pred_ids = np.argmax(test_probs * mean_w[None, :], axis=1)
        pred_labels = [ID2LABEL[int(i)] for i in pred_ids]
        sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: pred_labels})
        if not (sub_df[ID_COL].values == sample_sub[ID_COL].values).all():
            sub_df = sample_sub[[ID_COL]].merge(sub_df, on=ID_COL, how="left")
        validate_submission(sub_df, sample_sub, valid_labels=TARGET_CLASSES)
        sub_out = PREDS_DIR / f"sub_{args.model_prefix}_{args.exp_name}_optf1.csv"
        sub_df.to_csv(sub_out, index=False)
        print(f"[SAVED] Optimized Submission -> {sub_out}")


if __name__ == "__main__":
    main()
