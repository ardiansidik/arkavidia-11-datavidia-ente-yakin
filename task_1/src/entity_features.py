"""Strictly Leak-Free 10-Fold Subtraction Inner-OOF Entity Target Encoding & Behavioral Profiles.

For each outer fold f in {0..4}:
  - Inside train_fold (rows with fold != f), rows are deterministically partitioned into
    10 stratified-by-target sub-folds. Each sub-fold j obtains entity statistics computed
    strictly from the remaining 9 sub-folds (~90% of train_fold) via exact subtraction:
      ref_sum = total_train_fold_sum - subfold_j_sum
      ref_cnt = total_train_fold_cnt - subfold_j_cnt
    This guarantees zero intra-fold leakage, 10x speed, and close sample-size parity
    between train_fold (90% of 4/5 = 72% total) and val_fold (80% total).
  - val_fold (fold == f) and test use ALL 4 folds {k != f} as reference.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from task_1.src.config import ARTIFACTS_DIR, NUM_CLASSES, SEED, TEST_DIR, TRAIN_DIR

ENTITY_CACHE_DIR: Path = ARTIFACTS_DIR / "cache" / "entity_oof_v2"
ENTITY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
INNER_SPLITS: int = 10


def _compute_totals(
    ref_df: pl.DataFrame,
    group_col: str,
    target_classes: tuple[int, ...],
    bhv_cols: list[str],
) -> pl.DataFrame:
    """Aggregate raw sums and counts per entity key."""
    agg_exprs: list[pl.Expr] = [pl.len().alias("_cnt")]
    for k in target_classes:
        agg_exprs.append(pl.col(f"_y{k}").sum().alias(f"_sy{k}"))
    for c in bhv_cols:
        agg_exprs.append(pl.col(c).sum().alias(f"_sb_{c}"))
    return ref_df.group_by(group_col).agg(agg_exprs)


def _encode_query_from_totals(
    query_df: pl.DataFrame,
    total_stats: pl.DataFrame,
    sub_stats: pl.DataFrame | None,
    group_col: str,
    prefix: str,
    priors: np.ndarray,
    col_means: dict[str, float],
    smooth_ms: list[tuple[str, float]],
    target_classes: tuple[int, ...],
    bhv_specs: list[tuple[str, float]],
    n_ref_rows: int,
) -> pl.DataFrame:
    """Compute smoothed TE and behavioral averages via optional sub-fold subtraction."""
    q_joined = query_df.select([group_col]).join(total_stats, on=group_col, how="left")

    if sub_stats is not None:
        q_joined = q_joined.join(sub_stats, on=group_col, how="left", suffix="_sub")
        cnt_expr = (pl.col("_cnt").fill_null(0) - pl.col("_cnt_sub").fill_null(0)).cast(pl.Float32)
        sum_y_expr = {
            k: (pl.col(f"_sy{k}").fill_null(0.0) - pl.col(f"_sy{k}_sub").fill_null(0.0)).cast(pl.Float32)
            for k in target_classes
        }
        sum_b_expr = {
            c: (pl.col(f"_sb_{c}").fill_null(0.0) - pl.col(f"_sb_{c}_sub").fill_null(0.0)).cast(pl.Float32)
            for c, _ in bhv_specs
        }
    else:
        cnt_expr = pl.col("_cnt").fill_null(0).cast(pl.Float32)
        sum_y_expr = {k: pl.col(f"_sy{k}").fill_null(0.0).cast(pl.Float32) for k in target_classes}
        sum_b_expr = {c: pl.col(f"_sb_{c}").fill_null(0.0).cast(pl.Float32) for c, _ in bhv_specs}

    out_exprs: list[pl.Expr] = [
        (cnt_expr / float(n_ref_rows / 1_000_000.0)).alias(f"{prefix}_freq"),
    ]
    for tag, m_val in smooth_ms:
        denom = cnt_expr + float(m_val)
        for k in target_classes:
            out_exprs.append(
                ((sum_y_expr[k] + float(m_val * priors[k])) / denom).alias(f"{prefix}{tag}_te_c{k}")
            )
    for c, m_bhv in bhv_specs:
        denom_b = cnt_expr + float(m_bhv)
        p_val = float(col_means[c])
        out_exprs.append(
            ((sum_b_expr[c] + float(m_bhv * p_val)) / denom_b).alias(f"{prefix}_bhv_{c}")
        )

    return q_joined.select(out_exprs)


def build_or_load_fold_entity_features(
    fold_idx: int,
    folds: np.ndarray,
    y_true: np.ndarray,
    tr_pq: Path,
    te_pq: Path,
    use_cache: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return (tr_fold_entity_pl, va_fold_entity_pl, test_entity_pl) strictly leak-free for outer fold_idx."""
    c_tr = ENTITY_CACHE_DIR / f"fold{fold_idx}_tr.parquet"
    c_va = ENTITY_CACHE_DIR / f"fold{fold_idx}_va.parquet"
    c_te = ENTITY_CACHE_DIR / f"fold{fold_idx}_te.parquet"

    if use_cache and c_tr.exists() and c_va.exists() and c_te.exists():
        return pl.read_parquet(c_tr), pl.read_parquet(c_va), pl.read_parquet(c_te)

    tr_ids = pl.read_csv(
        TRAIN_DIR / "shipments.csv",
        columns=["customer_id", "courier_id", "hub_id", "package_id", "ship_month"],
    ).with_columns(
        (pl.col("hub_id") + "_" + pl.col("ship_month").cast(pl.String)).alias("hub_month")
    )
    te_ids = pl.read_csv(
        TEST_DIR / "shipments.csv",
        columns=["customer_id", "courier_id", "hub_id", "package_id", "ship_month"],
    ).with_columns(
        (pl.col("hub_id") + "_" + pl.col("ship_month").cast(pl.String)).alias("hub_month")
    )

    bhv_col_names = [
        "sc_qual_mean",
        "sc_qual_min",
        "sc_manual_rate",
        "sc_gap_mean",
        "sc_n_upaya_antar",
        "rt_dur_sum",
        "rt_speed_mean",
        "inv_n_klaim",
        "inv_days_max",
        "inv_amt_sum",
        "jumlah_catatan",
        "flag_alamat_baru",
        "is_cod",
        "declared_value_log",
    ]
    tr_bhv = pl.read_parquet(tr_pq, columns=bhv_col_names)
    te_bhv = pl.read_parquet(te_pq, columns=bhv_col_names)

    y_exprs = [pl.Series(f"_y{k}", (y_true == k).astype(np.float32)) for k in range(NUM_CLASSES)]
    full_ref = pl.concat([tr_ids, tr_bhv], how="horizontal").with_columns(
        [pl.Series("_fold", folds, dtype=pl.Int8)] + y_exprs
    )
    del tr_bhv
    gc.collect()

    all_classes = tuple(range(NUM_CLASSES))

    entity_specs = [
        (
            "courier_id",
            "cour",
            [("", 10.0)],
            all_classes,
            [
                ("sc_qual_mean", 10.0),
                ("sc_qual_min", 10.0),
                ("sc_manual_rate", 10.0),
                ("sc_gap_mean", 10.0),
                ("rt_dur_sum", 10.0),
                ("rt_speed_mean", 10.0),
                ("sc_n_upaya_antar", 10.0),
            ],
        ),
        (
            "customer_id",
            "cust",
            [("", 4.0), ("_s12", 12.0)],
            all_classes,
            [
                ("sc_n_upaya_antar", 4.0),
                ("sc_manual_rate", 4.0),
                ("sc_qual_mean", 4.0),
                ("inv_n_klaim", 4.0),
                ("inv_days_max", 4.0),
                ("inv_amt_sum", 4.0),
                ("jumlah_catatan", 4.0),
                ("flag_alamat_baru", 4.0),
                ("is_cod", 4.0),
                ("declared_value_log", 4.0),
            ],
        ),
        (
            "hub_id",
            "hub",
            [("", 20.0)],
            all_classes,
            [
                ("sc_gap_mean", 20.0),
                ("rt_dur_sum", 20.0),
                ("rt_speed_mean", 20.0),
                ("sc_qual_mean", 20.0),
                ("sc_manual_rate", 20.0),
            ],
        ),
        (
            "hub_month",
            "hm",
            [("", 15.0)],
            (0, 2, 5, 6),
            [
                ("sc_gap_mean", 15.0),
                ("rt_speed_mean", 15.0),
            ],
        ),
        (
            "package_id",
            "pkg",
            [("", 50.0)],
            all_classes,
            [],
        ),
    ]

    def _add_diffs(df_ent: pl.DataFrame, q_bhv: pl.DataFrame) -> pl.DataFrame:
        return df_ent.with_columns(
            [
                (q_bhv["sc_qual_mean"] - pl.col("cour_bhv_sc_qual_mean")).cast(pl.Float32).alias("diff_cour_sc_qual"),
                (q_bhv["sc_qual_min"] - pl.col("cour_bhv_sc_qual_min")).cast(pl.Float32).alias("diff_cour_sc_qual_min"),
                (q_bhv["sc_manual_rate"] - pl.col("cour_bhv_sc_manual_rate")).cast(pl.Float32).alias("diff_cour_sc_manual"),
                (q_bhv["sc_gap_mean"] - pl.col("cour_bhv_sc_gap_mean")).cast(pl.Float32).alias("diff_cour_sc_gap"),
                (q_bhv["rt_speed_mean"] - pl.col("cour_bhv_rt_speed_mean")).cast(pl.Float32).alias("diff_cour_rt_speed"),
                (q_bhv["sc_n_upaya_antar"] - pl.col("cust_bhv_sc_n_upaya_antar")).cast(pl.Float32).alias("diff_cust_upaya"),
                (q_bhv["inv_days_max"] - pl.col("cust_bhv_inv_days_max")).cast(pl.Float32).alias("diff_cust_inv_days"),
                (q_bhv["declared_value_log"] - pl.col("cust_bhv_declared_value_log")).cast(pl.Float32).alias("diff_cust_val_log"),
                (q_bhv["sc_gap_mean"] - pl.col("hub_bhv_sc_gap_mean")).cast(pl.Float32).alias("diff_hub_sc_gap"),
                (q_bhv["rt_speed_mean"] - pl.col("hub_bhv_rt_speed_mean")).cast(pl.Float32).alias("diff_hub_rt_speed"),
            ]
        )

    # Outer train_fold reference dataframe
    outer_tr_mask = folds != fold_idx
    outer_tr_df = full_ref.filter(pl.col("_fold") != fold_idx)
    n_outer_tr = len(outer_tr_df)

    # Create 10 deterministic stratified inner splits inside outer_tr_df
    y_outer_tr = y_true[outer_tr_mask]
    inner_folds = np.zeros(n_outer_tr, dtype=np.int8)
    iskf = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 100 + fold_idx)
    for j, (_, val_j) in enumerate(iskf.split(np.zeros(n_outer_tr), y_outer_tr)):
        inner_folds[val_j] = j
    outer_tr_df = outer_tr_df.with_columns(pl.Series("_inner", inner_folds, dtype=pl.Int8))

    # Precompute outer_tr totals once per entity
    outer_totals: dict[str, pl.DataFrame] = {}
    for grp_col, _, _, cls_tup, b_specs in entity_specs:
        b_cols = [c for c, _ in b_specs]
        outer_totals[grp_col] = _compute_totals(outer_tr_df, grp_col, cls_tup, b_cols)

    # Global priors & means for val/test (exact over 4 folds)
    outer_priors = np.array([float(outer_tr_df[f"_y{k}"].mean()) for k in range(NUM_CLASSES)], dtype=np.float64)
    outer_means = {c: float(outer_tr_df[c].mean()) for c in bhv_col_names}

    # Build train_fold entity features via exact subtraction per inner split
    tr_parts: list[tuple[np.ndarray, pl.DataFrame]] = []
    for sub_j in range(INNER_SPLITS):
        sub_mask = inner_folds == sub_j
        sub_df = outer_tr_df.filter(pl.col("_inner") == sub_j)
        ref_only_df = outer_tr_df.filter(pl.col("_inner") != sub_j)
        n_ref_sub = len(ref_only_df)
        sub_priors = np.array([float(ref_only_df[f"_y{k}"].mean()) for k in range(NUM_CLASSES)], dtype=np.float64)
        sub_means = {c: float(ref_only_df[c].mean()) for c in bhv_col_names}
        del ref_only_df

        blocks = []
        for grp_col, pref, smooth_ms, cls_tup, b_specs in entity_specs:
            b_cols = [c for c, _ in b_specs]
            sub_stats = _compute_totals(sub_df, grp_col, cls_tup, b_cols)
            enc_blk = _encode_query_from_totals(
                sub_df,
                outer_totals[grp_col],
                sub_stats,
                grp_col,
                pref,
                sub_priors,
                sub_means,
                smooth_ms,
                cls_tup,
                b_specs,
                n_ref_sub,
            )
            blocks.append(enc_blk)
        sub_out = _add_diffs(pl.concat(blocks, how="horizontal"), sub_df.select(bhv_col_names))
        tr_parts.append((np.where(sub_mask)[0], sub_out))

    cols_order = tr_parts[0][1].columns
    tr_arr = np.empty((n_outer_tr, len(cols_order)), dtype=np.float32)
    for local_idx, part_df in tr_parts:
        tr_arr[local_idx] = part_df.to_numpy()
    full_tr_entity = pl.DataFrame({c: tr_arr[:, i] for i, c in enumerate(cols_order)})
    del tr_parts, tr_arr, outer_tr_df
    gc.collect()

    # Build val_fold and test entity features from full 4-fold outer_totals
    va_df = full_ref.filter(pl.col("_fold") == fold_idx)
    va_blocks = [
        _encode_query_from_totals(
            va_df, outer_totals[grp_col], None, grp_col, pref, outer_priors, outer_means, smooth_ms, cls_tup, b_specs, n_outer_tr
        )
        for grp_col, pref, smooth_ms, cls_tup, b_specs in entity_specs
    ]
    va_entity = _add_diffs(pl.concat(va_blocks, how="horizontal"), va_df.select(bhv_col_names))

    te_blocks = [
        _encode_query_from_totals(
            te_ids, outer_totals[grp_col], None, grp_col, pref, outer_priors, outer_means, smooth_ms, cls_tup, b_specs, n_outer_tr
        )
        for grp_col, pref, smooth_ms, cls_tup, b_specs in entity_specs
    ]
    te_entity = _add_diffs(pl.concat(te_blocks, how="horizontal"), te_bhv)

    if use_cache:
        full_tr_entity.write_parquet(c_tr)
        va_entity.write_parquet(c_va)
        te_entity.write_parquet(c_te)

    del full_ref, outer_totals, tr_ids, te_ids, te_bhv, va_df
    gc.collect()
    return full_tr_entity, va_entity, te_entity
