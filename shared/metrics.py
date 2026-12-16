"""Evaluation metrics and submission sanity checks for Datavidia Arkavidia 11.0."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute official competition metric: unweighted Macro F1 across all classes."""
    return float(f1_score(y_true, y_pred, average="macro"))


def compute_per_class_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] | list[str],
) -> dict[str, float]:
    """Compute per-class F1 scores mapped to class names."""
    labels = list(range(len(class_names)))
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {name: float(score) for name, score in zip(class_names, scores)}


def validate_submission(
    sub_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    valid_labels: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Run strict sanity assertions on submission DataFrame."""
    assert len(sub_df) == len(sample_sub_df), (
        f"Row count mismatch! Expected {len(sample_sub_df)}, got {len(sub_df)}"
    )
    assert list(sub_df.columns) == list(sample_sub_df.columns), (
        f"Column mismatch! Expected {list(sample_sub_df.columns)}, got {list(sub_df.columns)}"
    )
    assert (sub_df.iloc[:, 0].values == sample_sub_df.iloc[:, 0].values).all(), (
        "ID alignment mismatch!"
    )
    assert not sub_df.isna().any().any(), "NaN detected in predictions!"

    target_col = sub_df.columns[1]
    if pd.api.types.is_numeric_dtype(sub_df[target_col]):
        assert np.isfinite(sub_df.iloc[:, 1:].values).all(), "Inf detected in predictions!"
    elif valid_labels is not None:
        observed = set(sub_df[target_col].unique())
        invalid = observed - set(valid_labels)
        assert not invalid, f"Invalid predicted labels detected: {invalid}"
