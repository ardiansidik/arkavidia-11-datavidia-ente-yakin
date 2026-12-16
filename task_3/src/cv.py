"""Lock 5-Fold Stratified CV splits per task_id for Task 3."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_3.src import config


def build_strata(df: pl.DataFrame) -> list[str]:
    """Construct hierarchical complexity strata merged safely to >= 10 tasks each."""
    raw_keys: list[str] = []
    mid_keys: list[str] = []
    coarse_keys: list[str] = []

    for in_tr, feq, mld, mv in zip(
        df["in_test_tr"].to_list(),
        df["frac_eq_len"].to_list(),
        df["mean_ldiff"].to_list(),
        df["max_word_variants"].to_list(),
    ):
        tr_flag = 1 if in_tr else 0
        if feq == 1.0:
            eq_bin = "all_eq"
        elif feq >= 0.5:
            eq_bin = "mid_eq"
        else:
            eq_bin = "low_eq"

        if mld <= 0.0:
            ld_bin = "le0"
        elif mld <= 1.5:
            ld_bin = "mid"
        else:
            ld_bin = "hi"

        if mv <= 2:
            var_bin = "v2"
        elif mv == 3:
            var_bin = "v3"
        else:
            var_bin = "v4p"

        raw_keys.append(f"{tr_flag}_{eq_bin}_{ld_bin}_{var_bin}")
        mid_keys.append(f"{tr_flag}_{eq_bin}_{var_bin}")
        coarse_keys.append(f"{tr_flag}_{eq_bin}")

    raw_counts = Counter(raw_keys)
    step1 = [r if raw_counts[r] >= 10 else m for r, m in zip(raw_keys, mid_keys)]
    step1_counts = Counter(step1)
    final_strata = [s if step1_counts[s] >= 10 else c for s, c in zip(step1, coarse_keys)]

    # Final safety guard: merge any stratum < 10 into f"{tr_flag}_other";
    # if f"{tr_flag}_other" itself has < N_FOLDS, merge into largest stratum of same tr_flag.
    final_counts = Counter(final_strata)
    for idx, (s, in_tr) in enumerate(zip(final_strata, df["in_test_tr"].to_list())):
        if final_counts[s] < 10:
            final_strata[idx] = f"{1 if in_tr else 0}_other"

    after_counts = Counter(final_strata)
    for tr_flag in (0, 1):
        other_key = f"{tr_flag}_other"
        if 0 < after_counts[other_key] < config.N_FOLDS:
            same_flag = [(k, v) for k, v in after_counts.items() if k.startswith(f"{tr_flag}_") and k != other_key]
            target_key = max(same_flag, key=lambda x: x[1])[0]
            final_strata = [target_key if s == other_key else s for s in final_strata]
    return final_strata


def main() -> None:
    seed_everything(config.SEED)

    fp = pl.read_parquet(config.FINGERPRINTS_PATH)
    tr_fp = fp.filter(pl.col("split") == "train").sort("task_id")
    assert len(tr_fp) == 30600, f"Expected 30600 train tasks, got {len(tr_fp)}"

    strata = build_strata(tr_fp)
    tr_fp = tr_fp.with_columns(pl.Series("stratum", strata))

    # Stratify separately within in_test_tr == False (30,450) and in_test_tr == True (150)
    # so every fold receives exact 6,120 total tasks and exact 30 TR-overlap tasks.
    folds = np.full(len(tr_fp), -1, dtype=np.int32)
    in_tr_arr = tr_fp["in_test_tr"].to_numpy()
    strata_arr = np.array(strata, dtype=object)

    skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    for flag in (False, True):
        mask = np.where(in_tr_arr == flag)[0]
        sub_strata = strata_arr[mask]
        for fold_id, (_, va_rel) in enumerate(skf.split(mask, sub_strata)):
            folds[mask[va_rel]] = fold_id

    assert (folds >= 0).all(), "Unassigned fold detected!"

    # Select deterministic stratified 400-task fast_val subset strictly inside Fold 0
    f0_idx = np.where(folds == 0)[0]
    f0_strata = strata_arr[f0_idx]
    f0_counts = Counter(f0_strata)
    f0_safe_strata = np.array(
        [s if f0_counts[s] >= 16 else f"{1 if in_tr_arr[i] else 0}_coarse" for i, s in zip(f0_idx, f0_strata)],
        dtype=object,
    )
    # Stratified split using n_splits=15 -> ~408 tasks, then trim stratified or use StratifiedShuffleSplit
    from sklearn.model_selection import StratifiedShuffleSplit

    sss = StratifiedShuffleSplit(n_splits=1, test_size=400, random_state=config.SEED)
    _, fast_rel = next(sss.split(f0_idx, f0_safe_strata))
    is_fast_val = np.zeros(len(tr_fp), dtype=bool)
    is_fast_val[f0_idx[fast_rel]] = True

    folds_df = pl.DataFrame(
        {
            "task_id": tr_fp["task_id"],
            "fold": pl.Series("fold", folds, dtype=pl.Int32),
            "stratum": pl.Series("stratum", strata, dtype=pl.Utf8),
            "in_test_tr": tr_fp["in_test_tr"].cast(pl.Boolean),
            "is_fast_val": pl.Series("is_fast_val", is_fast_val, dtype=pl.Boolean),
        }
    )

    # Hard verification assertions
    assert len(folds_df) == 30600
    assert folds_df["task_id"].n_unique() == 30600
    assert sum(folds_df.null_count().row(0)) == 0
    for f in range(config.N_FOLDS):
        sub = folds_df.filter(pl.col("fold") == f)
        assert len(sub) == 6120, f"Fold {f} size {len(sub)} != 6120"
        assert sub["in_test_tr"].sum() == 30, f"Fold {f} in_test_tr {sub['in_test_tr'].sum()} != 30"
    assert folds_df["is_fast_val"].sum() == 400
    assert folds_df.filter(pl.col("is_fast_val"))["fold"].unique().to_list() == [0]

    folds_df.write_parquet(config.FOLDS_PATH)

    # Report fold balance
    joined = tr_fp.join(folds_df.select(["task_id", "fold", "is_fast_val"]), on="task_id", how="left", maintain_order="left")
    summary = (
        joined.group_by("fold")
        .agg(
            [
                pl.len().alias("n_tasks"),
                pl.col("in_test_tr").sum().alias("n_tr_ov"),
                pl.col("is_fast_val").sum().alias("n_fast_val"),
                pl.col("frac_eq_len").mean().round(4).alias("mean_eq_len"),
                pl.col("mean_ldiff").mean().round(4).alias("mean_ldiff"),
                pl.col("max_word_variants").mean().round(4).alias("mean_max_var"),
            ]
        )
        .sort("fold")
    )
    print(f"Saved locked CV to: {config.FOLDS_PATH}")
    print(f"Total unique strata: {folds_df['stratum'].n_unique()}")
    print(summary)


if __name__ == "__main__":
    main()
