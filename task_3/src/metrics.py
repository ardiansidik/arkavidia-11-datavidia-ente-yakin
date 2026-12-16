"""Official Accuracy@2 evaluation metrics and submission validator for Task 3."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl

_VALID_OUT_RE = re.compile(r"^[a-z]+$")


def normalize_pred(s: Any) -> str:
    """Strip leading/trailing whitespace only (case-sensitive per Task 3 spec)."""
    if s is None:
        return ""
    if isinstance(s, float) and np.isnan(s):
        return ""
    return str(s).strip()


def compute_accuracy_at_1(y_true: Sequence[str], pred_1: Sequence[str]) -> float:
    """Compute Accuracy@1 where empty predictions always score 0."""
    assert len(y_true) == len(pred_1), f"Length mismatch: {len(y_true)} vs {len(pred_1)}"
    if len(y_true) == 0:
        return 0.0
    hits = 0
    for y, a in zip(y_true, pred_1):
        yn = normalize_pred(y)
        an = normalize_pred(a)
        if an != "" and yn != "" and an == yn:
            hits += 1
    return float(hits / len(y_true))


def compute_accuracy_at_2(
    y_true: Sequence[str],
    pred_1: Sequence[str],
    pred_2: Sequence[str],
) -> float:
    """Compute official competition metric Accuracy@2 (empty predictions always wrong)."""
    assert len(y_true) == len(pred_1) == len(pred_2), (
        f"Length mismatch: {len(y_true)}, {len(pred_1)}, {len(pred_2)}"
    )
    if len(y_true) == 0:
        return 0.0
    hits = 0
    for y, a, b in zip(y_true, pred_1, pred_2):
        yn = normalize_pred(y)
        an = normalize_pred(a)
        bn = normalize_pred(b)
        if yn != "" and ((an != "" and an == yn) or (bn != "" and bn == yn)):
            hits += 1
    return float(hits / len(y_true))


def compute_detailed_metrics(
    y_true: Sequence[str],
    pred_1: Sequence[str],
    pred_2: Sequence[str],
    query_lens: Sequence[int] | np.ndarray | None = None,
    fingerprints_df: pl.DataFrame | pd.DataFrame | None = None,
    task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy@1, Accuracy@2, @2 lift, duplicate rate, and diagnostic breakdowns."""
    n = len(y_true)
    assert n == len(pred_1) == len(pred_2)
    y_norm = [normalize_pred(y) for y in y_true]
    a_norm = [normalize_pred(a) for a in pred_1]
    b_norm = [normalize_pred(b) for b in pred_2]

    hit1 = np.array([1 if (a != "" and a == y) else 0 for y, a in zip(y_norm, a_norm)], dtype=np.float64)
    hit2 = np.array(
        [1 if (y != "" and ((a != "" and a == y) or (b != "" and b == y))) else 0 for y, a, b in zip(y_norm, a_norm, b_norm)],
        dtype=np.float64,
    )
    dup = np.array([1 if a == b else 0 for a, b in zip(a_norm, b_norm)], dtype=np.float64)

    acc1 = float(hit1.mean()) if n > 0 else 0.0
    acc2 = float(hit2.mean()) if n > 0 else 0.0
    out: dict[str, Any] = {
        "n_queries": int(n),
        "acc1": acc1,
        "acc2": acc2,
        "gain_at_2": float(acc2 - acc1),
        "dup_pred_rate": float(dup.mean()) if n > 0 else 0.0,
    }

    if query_lens is not None:
        ql = np.asarray(query_lens, dtype=np.int32)
        assert len(ql) == n
        buckets = {
            "len_1": ql == 1,
            "len_2_4": (ql >= 2) & (ql <= 4),
            "len_5_7": ql >= 5,
        }
        by_len: dict[str, dict[str, float | int]] = {}
        for name, mask in buckets.items():
            cnt = int(mask.sum())
            if cnt > 0:
                by_len[name] = {
                    "n": cnt,
                    "acc1": float(hit1[mask].mean()),
                    "acc2": float(hit2[mask].mean()),
                }
        out["by_query_len"] = by_len

    if fingerprints_df is not None:
        fp_pl = pl.from_pandas(fingerprints_df) if isinstance(fingerprints_df, pd.DataFrame) else fingerprints_df
        if "split" in fp_pl.columns:
            fp_tr = fp_pl.filter(pl.col("split") == "train")
        else:
            fp_tr = fp_pl

        is_all_eq: np.ndarray | None = None
        if task_ids is not None and "task_id" in fp_tr.columns and "frac_eq_len" in fp_tr.columns:
            eq_map = dict(zip(fp_tr["task_id"].to_list(), fp_tr["frac_eq_len"].to_list()))
            is_all_eq = np.array([eq_map.get(tid, -1.0) == 1.0 for tid in task_ids], dtype=bool)
        elif len(fp_pl) == n and "frac_eq_len" in fp_pl.columns:
            is_all_eq = fp_pl["frac_eq_len"].to_numpy() == 1.0

        if is_all_eq is not None:
            by_comp: dict[str, dict[str, float | int]] = {}
            for name, mask in [("all_eq_len", is_all_eq), ("len_changing", ~is_all_eq)]:
                cnt = int(mask.sum())
                if cnt > 0:
                    by_comp[name] = {
                        "n": cnt,
                        "acc1": float(hit1[mask].mean()),
                        "acc2": float(hit2[mask].mean()),
                    }
            out["by_complexity"] = by_comp

    return out


def validate_submission_task3(
    sub_df: pd.DataFrame | pl.DataFrame,
    sample_sub_df: pd.DataFrame | pl.DataFrame,
) -> dict[str, Any]:
    """Enforce strict Task 3 submission invariants and return diagnostics."""
    sub = sub_df.to_pandas() if isinstance(sub_df, pl.DataFrame) else sub_df
    sample = sample_sub_df.to_pandas() if isinstance(sample_sub_df, pl.DataFrame) else sample_sub_df

    assert len(sub) == len(sample), f"Row count mismatch! Expected {len(sample)}, got {len(sub)}"
    assert len(sub) == 4700, f"Expected 4700 rows per official Task 3 spec, got {len(sub)}"
    assert list(sub.columns) == ["row_id", "pred_1", "pred_2"], f"Column mismatch: {list(sub.columns)}"
    assert list(sub.columns) == list(sample.columns), f"Sample column mismatch: {list(sub.columns)}"
    assert (sub["row_id"].values == sample["row_id"].values).all(), "row_id alignment mismatch!"
    assert not sub.isna().any().any(), "NaN detected in submission!"

    p1 = [normalize_pred(x) for x in sub["pred_1"].tolist()]
    p2 = [normalize_pred(x) for x in sub["pred_2"].tolist()]

    for col_name, vals in (("pred_1", p1), ("pred_2", p2)):
        for i, v in enumerate(vals):
            assert v != "", f"Empty/whitespace prediction at {col_name} index {i} ({sub['row_id'].iloc[i]})"
            assert _VALID_OUT_RE.fullmatch(v) is not None, (
                f"Invalid characters in {col_name} at index {i} ({sub['row_id'].iloc[i]}): {v!r}"
            )

    dup_rate = float(np.mean([a == b for a, b in zip(p1, p2)]))
    lens = [len(x) for x in p1] + [len(x) for x in p2]
    return {
        "n_rows": int(len(sub)),
        "dup_pred_rate": dup_rate,
        "min_pred_len": int(min(lens)),
        "max_pred_len": int(max(lens)),
    }
