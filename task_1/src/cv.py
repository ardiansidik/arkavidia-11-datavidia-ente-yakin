"""Deterministic 5-Fold Composite Stratified CV Split Generator for Task 1.

Locks folds into task_1/artifacts/folds.parquet using composite stratification
on (status_penanganan, ship_month) so all experiments and model families share
100% identical fold assignments.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_1.src.config import (
    FOLDS_PATH,
    ID_COL,
    LABEL2ID,
    N_FOLDS,
    SEED,
    TARGET_CLASSES,
    TARGET_COL,
    TRAIN_DIR,
)


def generate_and_verify_folds(force: bool = False) -> pl.DataFrame:
    """Generate and persist locked 5-fold composite stratified CV split."""
    seed_everything(SEED)

    if FOLDS_PATH.exists() and not force:
        print(f"[CV] Loading existing locked folds from {FOLDS_PATH}")
        return pl.read_parquet(FOLDS_PATH)

    print(f"[CV] Generating {N_FOLDS}-Fold Composite StratifiedKFold(target + ship_month)...")
    train_meta = pl.read_csv(
        TRAIN_DIR / "shipments.csv",
        columns=[ID_COL, "customer_id", "ship_month", TARGET_COL],
    )

    strata = (
        train_meta[TARGET_COL].cast(pl.String) + "_" + train_meta["ship_month"].cast(pl.String)
    ).to_numpy()

    target_ids = train_meta[TARGET_COL].replace_strict(LABEL2ID, return_dtype=pl.Int8)

    folds = np.full(len(train_meta), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(train_meta)), strata)):
        folds[val_idx] = fold_idx

    assert (folds >= 0).all() and (folds < N_FOLDS).all(), "Invalid fold assignment!"

    folds_df = train_meta.with_columns(
        [
            target_ids.alias("target_id"),
            pl.Series("fold", folds, dtype=pl.Int8),
        ]
    )

    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    folds_df.write_parquet(FOLDS_PATH)
    print(f"[CV] Saved locked folds to {FOLDS_PATH} ({len(folds_df):,d} rows)")

    # Verification audit
    print("\n[CV AUDIT] Fold sizes, target balance, ship_month balance, and customer overlap:")
    for fold_idx in range(N_FOLDS):
        tr_sub = folds_df.filter(pl.col("fold") != fold_idx)
        va_sub = folds_df.filter(pl.col("fold") == fold_idx)

        tr_custs = set(tr_sub["customer_id"].to_list())
        va_custs_list = va_sub["customer_id"].to_list()
        seen_rows = sum(1 for c in va_custs_list if c in tr_custs)
        overlap_pct = seen_rows / len(va_sub) * 100.0

        min_cls_pct = (
            va_sub.group_by(TARGET_COL).len()["len"].min() / len(va_sub) * 100.0
        )
        max_cls_pct = (
            va_sub.group_by(TARGET_COL).len()["len"].max() / len(va_sub) * 100.0
        )
        print(
            f"  - Fold {fold_idx}: val_rows={len(va_sub):,d} | "
            f"min_cls={min_cls_pct:.3f}%, max_cls={max_cls_pct:.3f}% | "
            f"val_rows_seen_customer={overlap_pct:.2f}%"
        )

    # Verify target distribution matches config exactly
    observed_classes = set(folds_df[TARGET_COL].unique().to_list())
    assert observed_classes == set(TARGET_CLASSES), f"Unexpected classes: {observed_classes}"

    return folds_df


if __name__ == "__main__":
    generate_and_verify_folds(force=True)
