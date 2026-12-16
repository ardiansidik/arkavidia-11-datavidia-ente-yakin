"""Phase 0: Memory-Safe Relational EDA, Leakage Audit, and Adversarial Validation for Task 1.

Designed for 7.1 GiB RAM environment using Polars lazy scanning (pl.scan_csv) and explicit garbage collection.
"""

from __future__ import annotations

import gc
import hashlib
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_1.src.config import (
    ID_COL,
    SEED,
    TABLES,
    TARGET_CLASSES,
    TARGET_COL,
    TEST_DIR,
    TRAIN_DIR,
)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_single_table(t: str, shared_tables: set[str]) -> tuple[dict, dict]:
    tr_df = pl.read_csv(TRAIN_DIR / f"{t}.csv")
    tr_nulls = sum(tr_df[c].null_count() for c in tr_df.columns)
    tr_null_cols = [
        (c, tr_df[c].null_count(), round(tr_df[c].null_count() / len(tr_df) * 100, 4))
        for c in tr_df.columns
        if tr_df[c].null_count() > 0
    ]

    pk_map = {
        "shipments": "shipment_id",
        "scan_events": "event_id",
        "invoices": "invoice_id",
        "route_segments": "segment_id",
        "couriers": "courier_id",
        "customers": "customer_id",
        "hubs": "hub_id",
        "promotions": "promo_id",
        "service_packages": "package_id",
    }
    pk = pk_map[t]
    tr_pk_dups = len(tr_df) - tr_df[pk].n_unique()

    col_details = []
    for c in tr_df.columns:
        s = tr_df[c]
        null_c = s.null_count()
        n_uniq = s.n_unique()
        if s.dtype.is_numeric():
            col_details.append(
                f"    {c:26s} | {str(s.dtype):10s} | nulls={null_c:7,d} ({null_c/len(tr_df)*100:5.2f}%) "
                f"| uniq={n_uniq:9,d} | min={s.min()} | max={s.max()}"
            )
        else:
            sample_vals = s.drop_nulls().unique().head(5).to_list()
            col_details.append(
                f"    {c:26s} | {str(s.dtype):10s} | nulls={null_c:7,d} ({null_c/len(tr_df)*100:5.2f}%) "
                f"| uniq={n_uniq:9,d} | examples={sample_vals}"
            )

    tr_info = {
        "shape": tr_df.shape,
        "nulls": tr_nulls,
        "null_cols": tr_null_cols,
        "pk_dups": tr_pk_dups,
        "col_details": col_details,
    }
    del tr_df
    gc.collect()

    if t in shared_tables:
        te_info = {
            "shape": tr_info["shape"],
            "nulls": tr_info["nulls"],
            "null_cols": tr_info["null_cols"],
            "pk_dups": tr_info["pk_dups"],
        }
    else:
        te_df = pl.read_csv(TEST_DIR / f"{t}.csv")
        te_nulls = sum(te_df[c].null_count() for c in te_df.columns)
        te_null_cols = [
            (c, te_df[c].null_count(), round(te_df[c].null_count() / len(te_df) * 100, 4))
            for c in te_df.columns
            if te_df[c].null_count() > 0
        ]
        te_pk_dups = len(te_df) - te_df[pk].n_unique()
        te_info = {
            "shape": te_df.shape,
            "nulls": te_nulls,
            "null_cols": te_null_cols,
            "pk_dups": te_pk_dups,
        }
        del te_df
        gc.collect()

    return tr_info, te_info


def main() -> None:
    seed_everything(SEED)
    print("=" * 80)
    print("TASK 1 PHASE 0: RELATIONAL EDA, LEAKAGE AUDIT & ADVERSARIAL VALIDATION")
    print("=" * 80)

    # 1. Master / Dimension Table Byte-Identity Check
    print("\n[1] MASTER / DIMENSION TABLE IDENTITY CHECK (TRAIN vs TEST)")
    shared_tables = {"couriers", "customers", "hubs", "promotions", "service_packages"}
    for t in sorted(shared_tables):
        tr_md5 = md5_file(TRAIN_DIR / f"{t}.csv")
        te_md5 = md5_file(TEST_DIR / f"{t}.csv")
        print(f"  - {t:18s}: identical={tr_md5 == te_md5} (md5={tr_md5[:10]}...)")

    # 2. Table-by-Table Schema, Dimensions, Missing Values & PK Audit
    print("\n[2] SCHEMA, DIMENSIONS, MISSING VALUES & PK UNIQUENESS")
    all_tr_info = {}
    all_te_info = {}
    for t in TABLES:
        tr_info, te_info = inspect_single_table(t, shared_tables)
        all_tr_info[t] = tr_info
        all_te_info[t] = te_info
        print(
            f"  - {t:18s} | Train: {tr_info['shape'][0]:9,d} x {tr_info['shape'][1]:2d} "
            f"(nulls={tr_info['nulls']:,d}, pk_dups={tr_info['pk_dups']}) "
            f"| Test: {te_info['shape'][0]:9,d} x {te_info['shape'][1]:2d} "
            f"(nulls={te_info['nulls']:,d}, pk_dups={te_info['pk_dups']})"
        )
        if tr_info["null_cols"]:
            print(f"      * train nulls: {tr_info['null_cols']}")
        if t not in shared_tables and te_info["null_cols"]:
            print(f"      * test nulls : {te_info['null_cols']}")

    print("\n[2.1] DETAILED COLUMN SCHEMA & CARDINALITY (TRAIN)")
    for t in TABLES:
        tr_info = all_tr_info[t]
        print(f"\n  --- Table: {t} ({tr_info['shape'][0]:,d} rows, {tr_info['shape'][1]} cols) ---")
        for line in tr_info["col_details"]:
            print(line)

    # 3. Primary Key & Foreign Key Relationship Audit (Memory-Safe Lazy Joins)
    print("\n[3] PRIMARY KEY & FOREIGN KEY RELATIONAL AUDIT")
    tr_sh_ids = pl.scan_csv(TRAIN_DIR / "shipments.csv").select(["shipment_id", "customer_id", TARGET_COL]).collect()
    te_sh_ids = pl.scan_csv(TEST_DIR / "shipments.csv").select(["shipment_id", "customer_id"]).collect()

    overlap_ship = tr_sh_ids.select("shipment_id").join(te_sh_ids.select("shipment_id"), on="shipment_id", how="inner").height
    print(f"  - Train vs Test shipment_id overlap: {overlap_ship:,d}")

    for child in ["scan_events", "invoices", "route_segments"]:
        for split_name, sh_base, split_dir in [
            ("Train", tr_sh_ids, TRAIN_DIR),
            ("Test", te_sh_ids, TEST_DIR),
        ]:
            cnt_df = pl.scan_csv(split_dir / f"{child}.csv").group_by("shipment_id").len().collect()
            joined = sh_base.select("shipment_id").join(cnt_df, on="shipment_id", how="left").with_columns(
                pl.col("len").fill_null(0)
            )
            zero_cnt = joined.filter(pl.col("len") == 0).height
            matched_ship_cnt = cnt_df.join(sh_base.select("shipment_id"), on="shipment_id", how="inner").height
            orphan_ship_cnt = len(cnt_df) - matched_ship_cnt
            print(
                f"  - 1-to-Many {split_name:5s} shipments -> {child:15s}: "
                f"min={joined['len'].min()}, mean={joined['len'].mean():.3f}, "
                f"median={joined['len'].median():.1f}, max={joined['len'].max()}, "
                f"zero_rows={zero_cnt:,d} ({zero_cnt/len(sh_base)*100:.3f}%), orphan_shipment_ids={orphan_ship_cnt:,d}"
            )
            # Check correlation between child count / zero_rows and target in Train
            if split_name == "Train":
                with_tgt = sh_base.join(cnt_df, on="shipment_id", how="left").with_columns(
                    pl.col("len").fill_null(0)
                )
                by_tgt = (
                    with_tgt.group_by(TARGET_COL)
                    .agg(
                        pl.len().alias("n_ship"),
                        pl.col("len").mean().round(2).alias("mean_rows"),
                        (pl.col("len") == 0).mean().mul(100).round(2).alias("zero_pct"),
                    )
                    .sort("n_ship", descending=True)
                )
                summary_t = ", ".join(
                    f"{r[TARGET_COL]}: mean={r['mean_rows']}, zero={r['zero_pct']}%"
                    for r in by_tgt.iter_rows(named=True)
                )
                print(f"      * Train {child} per target: {summary_t}")
            del cnt_df, joined
            gc.collect()

    # Check FK integrity
    print("\n  --- Foreign Key Integrity Checks ---")
    fk_checks = [
        ("shipments", "customer_id", "customers", "customer_id"),
        ("shipments", "courier_id", "couriers", "courier_id"),
        ("shipments", "hub_id", "hubs", "hub_id"),
        ("shipments", "package_id", "service_packages", "package_id"),
        ("shipments", "promo_id", "promotions", "promo_id"),
        ("scan_events", "hub_id", "hubs", "hub_id"),
        ("route_segments", "segmen_hub_id", "hubs", "hub_id"),
        ("couriers", "hub_id", "hubs", "hub_id"),
        ("invoices", "customer_id", "customers", "customer_id"),
    ]
    for src_t, src_c, dst_t, dst_c in fk_checks:
        dst_vals = pl.scan_csv(TRAIN_DIR / f"{dst_t}.csv").select(dst_c).unique().collect()[dst_c]
        tr_unm = (
            pl.scan_csv(TRAIN_DIR / f"{src_t}.csv")
            .select(src_c)
            .filter(pl.col(src_c).is_not_null() & ~pl.col(src_c).is_in(dst_vals))
            .collect()
        )
        te_unm = (
            pl.scan_csv(TEST_DIR / f"{src_t}.csv")
            .select(src_c)
            .filter(pl.col(src_c).is_not_null() & ~pl.col(src_c).is_in(dst_vals))
            .collect()
        )
        examples = tr_unm[src_c].unique().head(5).to_list() if len(tr_unm) > 0 else []
        print(
            f"  - {src_t}.{src_c} -> {dst_t}.{dst_c}: "
            f"train_unmatched={len(tr_unm):,d}, test_unmatched={len(te_unm):,d}"
            f"{f' (values={examples})' if examples else ''}"
        )

    # Check invoices.customer_id vs shipments.customer_id
    for split_name, sh_base, split_dir in [("Train", tr_sh_ids, TRAIN_DIR), ("Test", te_sh_ids, TEST_DIR)]:
        inv_c = pl.scan_csv(split_dir / "invoices.csv").select(["shipment_id", "customer_id"]).collect()
        m = inv_c.join(sh_base.select(["shipment_id", "customer_id"]), on="shipment_id", how="inner", suffix="_ship")
        mm = m.filter(pl.col("customer_id") != pl.col("customer_id_ship")).height
        print(f"  - {split_name} invoices.customer_id != shipments.customer_id: {mm:,d} / {len(m):,d}")
        del inv_c, m
        gc.collect()

    del tr_sh_ids, te_sh_ids
    gc.collect()

    # Load shipments only for sections 3.2, 4, 5.1, 6
    tr_sh = pl.read_csv(TRAIN_DIR / "shipments.csv")
    te_sh = pl.read_csv(TEST_DIR / "shipments.csv")

    print("\n  --- Train vs Test Entity Overlap in Shipments ---")
    for ent_col in ["customer_id", "courier_id", "hub_id", "package_id", "promo_id", "kota_asal", "kota_tujuan"]:
        tr_ents = tr_sh[ent_col].drop_nulls().unique()
        te_ents = te_sh[ent_col].drop_nulls().unique()
        shared_uniq = te_ents.filter(te_ents.is_in(tr_ents)).len()
        te_rows_in_tr = te_sh.filter(pl.col(ent_col).is_in(tr_ents)).height
        print(
            f"  - {ent_col:14s}: train_uniq={len(tr_ents):7,d}, test_uniq={len(te_ents):7,d}, "
            f"shared_uniq={shared_uniq:7,d} ({shared_uniq/max(len(te_ents),1)*100:6.2f}% of test uniq), "
            f"test_rows_seen_in_train={te_rows_in_tr:7,d} ({te_rows_in_tr/len(te_sh)*100:6.2f}%)"
        )

    # Check if customer_id is partitioned between train and test or shared!
    print("\n  --- Customer Repeat Shipments & Target Homogeneity Audit ---")
    cust_cnt = tr_sh.group_by("customer_id").agg(
        pl.len().alias("n_ship"),
        pl.col(TARGET_COL).n_unique().alias("n_uniq_target"),
    )
    multi_c = cust_cnt.filter(pl.col("n_ship") > 1)
    same_tgt = multi_c.filter(pl.col("n_uniq_target") == 1).height
    print(
        f"  - Train unique customers: {len(cust_cnt):,d} | Customers with >1 shipment: {len(multi_c):,d} "
        f"({len(multi_c)/len(cust_cnt)*100:.2f}%) | Max shipments/customer: {cust_cnt['n_ship'].max()} | "
        f"Multi-shipment customers with single unique target: {same_tgt:,d} ({same_tgt/max(len(multi_c),1)*100:.2f}%)"
    )

    # 4. Target Distribution Audit
    print("\n[4] TARGET DISTRIBUTION AUDIT (status_penanganan)")
    tgt_counts = (
        tr_sh.group_by(TARGET_COL)
        .len()
        .with_columns((pl.col("len") / len(tr_sh) * 100.0).alias("pct"))
        .sort("len", descending=True)
    )
    for row in tgt_counts.iter_rows(named=True):
        print(f"  - {row[TARGET_COL]:22s}: {row['len']:9,d} ({row['pct']:6.3f}%)")
    max_c = tgt_counts["len"].max()
    min_c = tgt_counts["len"].min()
    print(f"  - Max/Min Class Imbalance Ratio: {max_c / min_c:.2f}x ({max_c:,d} vs {min_c:,d})")

    # 5. Temporal & Future / Post-Event Leakage Audit
    print("\n[5] TEMPORAL & POST-EVENT LEAKAGE AUDIT")
    for time_col in ["ship_month", "ship_dow", "ship_hour"]:
        tr_dist = (
            tr_sh.group_by(time_col)
            .len()
            .with_columns((pl.col("len") / len(tr_sh) * 100).round(3).alias("tr_pct"))
            .sort(time_col)
        )
        te_dist = (
            te_sh.group_by(time_col)
            .len()
            .with_columns((pl.col("len") / len(te_sh) * 100).round(3).alias("te_pct"))
            .sort(time_col)
        )
        comp = tr_dist.join(te_dist, on=time_col, how="full", coalesce=True).sort(time_col)
        max_diff = (comp["tr_pct"] - comp["te_pct"]).abs().max()
        print(f"  - Temporal distribution {time_col:12s}: max_abs_pct_diff(train vs test) = {max_diff:.3f}%")
        if time_col == "ship_month":
            for r in comp.iter_rows(named=True):
                print(
                    f"      month={r['ship_month']:2d} | train={r['len']:7,d} ({r['tr_pct']:6.3f}%) "
                    f"| test={r['len_right']:6,d} ({r['te_pct']:6.3f}%)"
                )

    print("\n  --- Target Class Proportions Across ship_month (Min% to Max% across 12 months) ---")
    month_tgt = (
        tr_sh.group_by(["ship_month", TARGET_COL])
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("ship_month") * 100).alias("pct"))
    )
    for cls in TARGET_CLASSES:
        sub = month_tgt.filter(pl.col(TARGET_COL) == cls)
        print(f"      {cls:22s}: min_month_pct={sub['pct'].min():.3f}%, max_month_pct={sub['pct'].max():.3f}%")

    # Keep only shipment_id and status_penanganan in memory while auditing child tables
    tr_sh_target = tr_sh.select(["shipment_id", "ship_month", "distance_km", TARGET_COL])
    te_sh_meta = te_sh.select(["shipment_id", "ship_month", "distance_km"])
    del tr_sh, te_sh
    gc.collect()

    # Audit scan_events (Lazy)
    print("\n  --- scan_events.event_type Distribution (Train vs Test) ---")
    sc_tr_tot = all_tr_info["scan_events"]["shape"][0]
    sc_te_tot = all_te_info["scan_events"]["shape"][0]
    sc_tr_dist = (
        pl.scan_csv(TRAIN_DIR / "scan_events.csv")
        .group_by("event_type")
        .len()
        .with_columns((pl.col("len") / sc_tr_tot * 100).round(3).alias("tr_pct"))
        .collect()
    )
    sc_te_dist = (
        pl.scan_csv(TEST_DIR / "scan_events.csv")
        .group_by("event_type")
        .len()
        .with_columns((pl.col("len") / sc_te_tot * 100).round(3).alias("te_pct"))
        .collect()
    )
    sc_comp = sc_tr_dist.join(sc_te_dist, on="event_type", how="full", coalesce=True).sort("tr_pct", descending=True)
    for r in sc_comp.iter_rows(named=True):
        print(
            f"      event_type={str(r['event_type']):22s} | train={r['len']:9,d} ({r['tr_pct']:6.3f}%) "
            f"| test={r['len_right']:8,d} ({r['te_pct']:6.3f}%)"
        )

    print("\n  --- Last scan_event per shipment vs status_penanganan in Train ---")
    last_sc_tr = (
        pl.scan_csv(TRAIN_DIR / "scan_events.csv")
        .group_by("shipment_id", maintain_order=True)
        .agg(
            pl.col("event_type").last().alias("last_event_type"),
            pl.len().alias("n_scans"),
            pl.col("gap_hours").sum().alias("sum_gap_hours"),
        )
        .collect()
    )
    sh_last_sc = tr_sh_target.join(last_sc_tr, on="shipment_id", how="left")
    ct_last = (
        sh_last_sc.group_by(["last_event_type", TARGET_COL])
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("last_event_type") * 100).round(2).alias("row_pct"))
        .sort(["last_event_type", "len"], descending=[False, True])
    )
    for ev in sorted(ct_last["last_event_type"].unique().to_list(), key=lambda x: str(x)):
        top3 = ct_last.filter(pl.col("last_event_type") == ev).head(4)
        summary_str = ", ".join(
            f"{r[TARGET_COL]}={r['row_pct']:.1f}% ({r['len']:,d})" for r in top3.iter_rows(named=True)
        )
        print(f"      last_event={str(ev):22s} -> {summary_str}")
    del last_sc_tr, sh_last_sc, ct_last
    gc.collect()

    # Audit invoices (Lazy)
    print("\n  --- invoices Distribution (Train vs Test) & Target Association ---")
    inv_tr_tot = all_tr_info["invoices"]["shape"][0]
    inv_te_tot = all_te_info["invoices"]["shape"][0]
    for inv_col in ["invoice_type", "payment_status", "is_penalty", "issued_month"]:
        i_tr = (
            pl.scan_csv(TRAIN_DIR / "invoices.csv")
            .group_by(inv_col)
            .len()
            .with_columns((pl.col("len") / inv_tr_tot * 100).round(3).alias("tr_pct"))
            .collect()
        )
        i_te = (
            pl.scan_csv(TEST_DIR / "invoices.csv")
            .group_by(inv_col)
            .len()
            .with_columns((pl.col("len") / inv_te_tot * 100).round(3).alias("te_pct"))
            .collect()
        )
        icomp = i_tr.join(i_te, on=inv_col, how="full", coalesce=True).sort("tr_pct", descending=True)
        if inv_col == "issued_month":
            max_m_diff = (icomp["tr_pct"] - icomp["te_pct"]).abs().max()
            print(f"      invoices.issued_month max_abs_pct_diff(train vs test) = {max_m_diff:.3f}%")
        else:
            for r in icomp.iter_rows(named=True):
                print(
                    f"      {inv_col}={str(r[inv_col]):18s} | train={r['len']:8,d} ({r['tr_pct']:6.3f}%) "
                    f"| test={r['len_right']:7,d} ({r['te_pct']:6.3f}%)"
                )

    # Check invoices.issued_month vs shipments.ship_month and invoice_type vs status_penanganan
    inv_tr_sub = pl.scan_csv(TRAIN_DIR / "invoices.csv").select(
        ["shipment_id", "invoice_type", "payment_status", "issued_month", "is_penalty", "days_to_pay"]
    ).collect()
    inv_sh = inv_tr_sub.join(tr_sh_target, on="shipment_id", how="inner")
    month_diff_cnt = inv_sh.filter(pl.col("issued_month") != pl.col("ship_month")).height
    print(f"      Train invoices with issued_month != ship_month: {month_diff_cnt:,d} / {len(inv_sh):,d}")
    for col_check in ["invoice_type", "payment_status"]:
        ct_inv = (
            inv_sh.group_by([col_check, TARGET_COL])
            .len()
            .with_columns((pl.col("len") / pl.col("len").sum().over(col_check) * 100).round(2).alias("row_pct"))
            .sort([col_check, "len"], descending=[False, True])
        )
        for val in sorted(ct_inv[col_check].unique().to_list(), key=lambda x: str(x)):
            top3 = ct_inv.filter(pl.col(col_check) == val).head(4)
            s_str = ", ".join(f"{r[TARGET_COL]}={r['row_pct']:.1f}% ({r['len']:,d})" for r in top3.iter_rows(named=True))
            print(f"      {col_check}={str(val):16s} -> {s_str}")
    del inv_tr_sub, inv_sh
    gc.collect()

    # Audit route_segments (Lazy)
    print("\n  --- route_segments.moda Distribution (Train vs Test) & Distance Audit ---")
    rt_tr_tot = all_tr_info["route_segments"]["shape"][0]
    rt_te_tot = all_te_info["route_segments"]["shape"][0]
    r_tr = (
        pl.scan_csv(TRAIN_DIR / "route_segments.csv")
        .group_by("moda")
        .len()
        .with_columns((pl.col("len") / rt_tr_tot * 100).round(3).alias("tr_pct"))
        .collect()
    )
    r_te = (
        pl.scan_csv(TEST_DIR / "route_segments.csv")
        .group_by("moda")
        .len()
        .with_columns((pl.col("len") / rt_te_tot * 100).round(3).alias("te_pct"))
        .collect()
    )
    rcomp = r_tr.join(r_te, on="moda", how="full", coalesce=True).sort("tr_pct", descending=True)
    for r in rcomp.iter_rows(named=True):
        print(
            f"      moda={str(r['moda']):18s} | train={r['len']:8,d} ({r['tr_pct']:6.3f}%) "
            f"| test={r['len_right']:7,d} ({r['te_pct']:6.3f}%)"
        )

    rt_agg_tr = (
        pl.scan_csv(TRAIN_DIR / "route_segments.csv")
        .group_by("shipment_id")
        .agg(
            pl.len().alias("n_seg"),
            pl.col("jarak_segmen_km").sum().alias("sum_jarak_km"),
            pl.col("durasi_jam").sum().alias("sum_durasi_jam"),
        )
        .collect()
    )
    rt_sh_tr = tr_sh_target.join(rt_agg_tr, on="shipment_id", how="left").with_columns(
        (pl.col("sum_jarak_km") / pl.col("distance_km")).alias("dist_ratio")
    )
    by_tgt_rt = (
        rt_sh_tr.group_by(TARGET_COL)
        .agg(
            pl.col("n_seg").mean().round(2).alias("mean_seg"),
            pl.col("dist_ratio").mean().round(3).alias("mean_dist_ratio"),
            pl.col("sum_durasi_jam").mean().round(2).alias("mean_durasi_jam"),
        )
    )
    for r in by_tgt_rt.iter_rows(named=True):
        print(
            f"      target={r[TARGET_COL]:22s} | mean_segments={r['mean_seg']} "
            f"| sum_seg_dist/ship_dist={r['mean_dist_ratio']} | mean_durasi_jam={r['mean_durasi_jam']}"
        )
    del rt_agg_tr, rt_sh_tr, tr_sh_target, te_sh_meta
    gc.collect()

    # 6. Adversarial Validation (Train vs Test on shipments + child table counts)
    print("\n[6] ADVERSARIAL VALIDATION (TRAIN vs TEST SHIFT AUDIT)")
    tr_sh = pl.read_csv(TRAIN_DIR / "shipments.csv").drop(TARGET_COL)
    te_sh = pl.read_csv(TEST_DIR / "shipments.csv")

    feat_cols = [c for c in te_sh.columns if c != ID_COL]
    tr_dup_feats = len(tr_sh) - tr_sh.select(feat_cols).n_unique()
    te_dup_feats = len(te_sh) - te_sh.select(feat_cols).n_unique()
    print(f"  - Duplicate feature rows in shipments (excl ID): train={tr_dup_feats:,d}, test={te_dup_feats:,d}")

    # Attach child table counts to check if child table availability shifts between train and test
    for child in ["scan_events", "invoices", "route_segments"]:
        tr_cnt = pl.scan_csv(TRAIN_DIR / f"{child}.csv").group_by("shipment_id").len().rename({"len": f"cnt_{child}"}).collect()
        te_cnt = pl.scan_csv(TEST_DIR / f"{child}.csv").group_by("shipment_id").len().rename({"len": f"cnt_{child}"}).collect()
        tr_sh = tr_sh.join(tr_cnt, on="shipment_id", how="left").with_columns(pl.col(f"cnt_{child}").fill_null(0))
        te_sh = te_sh.join(te_cnt, on="shipment_id", how="left").with_columns(pl.col(f"cnt_{child}").fill_null(0))
        del tr_cnt, te_cnt
        gc.collect()

    tr_sh = tr_sh.with_columns(pl.lit(0, dtype=pl.Int8).alias("is_test"))
    te_sh = te_sh.with_columns(pl.lit(1, dtype=pl.Int8).alias("is_test"))
    full_adv = pl.concat([tr_sh, te_sh], how="vertical")
    del tr_sh, te_sh
    gc.collect()

    all_adv_cols = [c for c in full_adv.columns if c not in (ID_COL, "is_test")]
    high_card_ids = ["customer_id", "courier_id", "hub_id", "package_id", "promo_id"]
    raw_feat_cols = [c for c in all_adv_cols if c not in high_card_ids]

    # Pre-encode all columns in full_adv to Float32 using lexicographical order (to avoid train-before-test physical ID leakage!)
    cat_cols = [c for c in all_adv_cols if full_adv[c].dtype == pl.String or full_adv[c].dtype == pl.Categorical]
    exprs = []
    for c in all_adv_cols:
        if c in cat_cols:
            exprs.append(
                pl.col(c).fill_null("__MISSING__").rank("dense").cast(pl.Float32).alias(c)
            )
        else:
            exprs.append(pl.col(c).cast(pl.Float32).alias(c))
    full_adv = full_adv.with_columns(exprs)

    y_adv = full_adv["is_test"].to_numpy()

    def run_adv_val(feature_names: list[str], label: str) -> float:
        X_num = full_adv.select(feature_names).to_numpy()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof = np.zeros(len(y_adv), dtype=np.float32)
        importances = np.zeros(len(feature_names), dtype=np.float64)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_num, y_adv)):
            model = lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.1,
                num_leaves=31,
                subsample_for_bin=100000,
                random_state=SEED + fold,
                n_jobs=8,
                verbose=-1,
            )
            model.fit(
                X_num[tr_idx],
                y_adv[tr_idx],
                eval_set=[(X_num[va_idx], y_adv[va_idx])],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            oof[va_idx] = model.predict_proba(X_num[va_idx])[:, 1]
            importances += model.feature_importances_ / 5.0

        auc = roc_auc_score(y_adv, oof)
        print(f"  - Adversarial ROC-AUC ({label}): {auc:.5f}")
        top_idx = np.argsort(importances)[::-1][:10]
        top_str = ", ".join(f"{feature_names[i]}({importances[i]:.1f})" for i in top_idx)
        print(f"    Top features: {top_str}")
        del X_num
        gc.collect()
        return float(auc)

    run_adv_val(raw_feat_cols, "Shipments + child counts (excl. entity IDs)")
    run_adv_val(all_adv_cols, "All 36 Shipments features + child counts (incl. entity IDs)")

    print("\n" + "=" * 80)
    print("PHASE 0 EDA & LEAKAGE AUDIT COMPLETED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    main()
