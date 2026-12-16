"""Modular, memory-safe, leakage-free feature engineering pipeline for Task 1.

Supports controlled feature-set ablations and out-of-core Parquet streaming
for low-RAM environments (7.1 GiB RAM):
- "baseline":   Raw shipments.csv features (excl. high-card entity IDs) -> E01
- "master":     Baseline + 5 Master dimension joins + Domain interactions -> E02
- "relational": Master + Operational trail aggregations (scan_events, route_segments, invoices) -> E03
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Tuple

import numpy as np
import polars as pl

from task_1.src.config import ARTIFACTS_DIR, ID_COL, TARGET_COL, TEST_DIR, TRAIN_DIR

CACHE_DIR: Path = ARTIFACTS_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HIGH_CARD_ENTITY_IDS: tuple[str, ...] = ("customer_id", "courier_id", "hub_id")

SHIPMENTS_CAT_COLS: tuple[str, ...] = (
    "package_id",
    "promo_id",
    "channel",
    "pickup_type",
    "goods_category",
    "dest_region",
    "kota_asal",
    "kota_tujuan",
)

MASTER_CAT_COLS: tuple[str, ...] = (
    "cust_region",
    "cust_segment",
    "cust_preferred_payment",
    "cust_loyalty_tier",
    "cust_kota_tipe",
    "cust_metode_notifikasi",
    "cour_vehicle_type",
    "cour_contract_type",
    "cour_shift_code",
    "hub_region",
    "hub_type",
    "pkg_speed_class",
    "pkg_handling_class",
    "promo_nama",
    "promo_tipe",
)

RELATIONAL_CAT_COLS: tuple[str, ...] = (
    "sc_first_event",
    "sc_last_event",
    "sc_second_last_event",
    "sc_last_device",
    "rt_first_moda",
    "rt_last_moda",
    "inv_klaim_pay_status",
)

# Verified Gaussian N(50, 12^2) decoys (MI ~ 0.0000) & zero-split/overfit high-card categoricals
DECOY_AND_NOISE_COLS: tuple[str, ...] = (
    "skor_prioritas_kirim",
    "indeks_rute_sekunder",
    "faktor_muatan_internal",
    "varian_cuaca_rute",
    "indeks_waktu_proses",
    "skor_kualitas_cek",
    "cod_policy_mismatch",
    "sc_first_event",
    "volume_l_isna",
    "cour_score_isna",
    "inv_disc_nulls",
    "inv_delayed_month_cnt",
    "promo_tipe",
    "is_promo",
    "is_over_pkg_max_weight",
    "sc_is_last_selesai",
)

HIGH_VAR_NOMINAL_CATS: tuple[str, ...] = (
    "kota_asal",
    "kota_tujuan",
    "package_id",
    "promo_id",
)


class InFoldFeatureTransformer:
    """Strictly in-fold Polars-native ordinal encoder returning contiguous float32 arrays.

    Equivalent to sklearn OrdinalEncoder(handle_unknown='use_encoded_value',
    unknown_value=-1, encoded_missing_value=-2) without pandas object overhead.
    """

    def __init__(self, num_cols: list[str], cat_cols: list[str]) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.feature_names = self.num_cols + self.cat_cols
        self.cat_mappings: dict[str, dict[str, float]] = {}

    def fit(self, df: pl.DataFrame) -> "InFoldFeatureTransformer":
        """Learn category -> float32 index mappings strictly from train_fold."""
        self.cat_mappings = {}
        for c in self.cat_cols:
            uniq_vals = sorted(
                v for v in df[c].drop_nulls().unique().to_list() if v != "__MISSING__"
            )
            mapping: dict[str, float] = {val: float(idx) for idx, val in enumerate(uniq_vals)}
            mapping["__MISSING__"] = -2.0
            self.cat_mappings[c] = mapping
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        """Transform a Polars DataFrame into a float32 feature matrix."""
        n_rows = len(df)
        n_cols = len(self.feature_names)
        out = np.empty((n_rows, n_cols), dtype=np.float32)

        for i, c in enumerate(self.num_cols):
            out[:, i] = df[c].to_numpy().astype(np.float32, copy=False)

        offset = len(self.num_cols)
        if self.cat_cols:
            cat_exprs = [
                pl.col(c)
                .fill_null("__MISSING__")
                .replace_strict(self.cat_mappings[c], default=-1.0, return_dtype=pl.Float32)
                .alias(c)
                for c in self.cat_cols
            ]
            encoded_cats = df.select(cat_exprs)
            for j, c in enumerate(self.cat_cols):
                out[:, offset + j] = encoded_cats[c].to_numpy().astype(np.float32, copy=False)

        return out

    def fit_transform(self, df: pl.DataFrame) -> np.ndarray:
        """Fit mappings on train_fold and transform to float32 matrix."""
        return self.fit(df).transform(df)


def _downcast_polars_frame(df: pl.DataFrame, cat_cols: set[str]) -> pl.DataFrame:
    """Cast numeric columns to Float32 and categoricals to clean String."""
    exprs = []
    for c in df.columns:
        if c == ID_COL:
            exprs.append(pl.col(c).cast(pl.String))
        elif c in cat_cols or df[c].dtype == pl.String or df[c].dtype == pl.Categorical:
            exprs.append(pl.col(c).fill_null("__MISSING__").cast(pl.String))
        elif df[c].dtype == pl.Boolean:
            exprs.append(pl.col(c).cast(pl.Float32))
        else:
            exprs.append(pl.col(c).cast(pl.Float32))
    return df.with_columns(exprs)


def build_master_block(split_dir: Path, is_train: bool) -> pl.DataFrame:
    """Build shipments + 5 master table joins + domain interaction features."""
    sh = pl.read_csv(split_dir / "shipments.csv")
    if is_train and TARGET_COL in sh.columns:
        sh = sh.drop(TARGET_COL)

    cust = pl.read_csv(split_dir / "customers.csv").rename(
        {
            "region": "cust_region",
            "segment": "cust_segment",
            "tenure_months": "cust_tenure_months",
            "credit_score": "cust_credit_score",
            "is_business": "cust_is_business",
            "preferred_payment": "cust_preferred_payment",
            "loyalty_tier": "cust_loyalty_tier",
            "address_quality": "cust_address_quality",
            "complaint_index": "cust_complaint_index",
            "is_verified": "cust_is_verified",
            "kota_tipe": "cust_kota_tipe",
            "metode_notifikasi": "cust_metode_notifikasi",
            "tagihan_langganan": "cust_tagihan_langganan",
        }
    )
    cour = pl.read_csv(split_dir / "couriers.csv").drop("hub_id").rename(
        {
            "vehicle_type": "cour_vehicle_type",
            "experience_years": "cour_experience_years",
            "contract_type": "cour_contract_type",
            "courier_score": "cour_score",
            "shift_code": "cour_shift_code",
            "training_level": "cour_training_level",
            "jarak_domisili_hub_km": "cour_jarak_domisili_km",
            "kapasitas_muatan_kg": "cour_kapasitas_kg",
            "sertifikasi_hazardous": "cour_sertifikasi_hazardous",
        }
    )
    hubs = pl.read_csv(split_dir / "hubs.csv").rename(
        {
            "region": "hub_region",
            "hub_type": "hub_type",
            "automation_level": "hub_automation_level",
            "capacity_index": "hub_capacity_index",
            "density_index": "hub_density_index",
            "luas_gudang_m2": "hub_luas_gudang_m2",
            "jam_buka": "hub_jam_buka",
            "jam_tutup": "hub_jam_tutup",
        }
    )
    pkgs = pl.read_csv(split_dir / "service_packages.csv").rename(
        {
            "speed_class": "pkg_speed_class",
            "handling_class": "pkg_handling_class",
            "insurance_default": "pkg_insurance_default",
            "cod_allowed": "pkg_cod_allowed",
            "cost_multiplier": "pkg_cost_multiplier",
            "max_weight_kg": "pkg_max_weight_kg",
            "fragile_score": "pkg_fragile_score",
            "estimasi_hari": "pkg_estimasi_hari",
            "biaya_dasar": "pkg_biaya_dasar",
        }
    )
    promos = pl.read_csv(split_dir / "promotions.csv").rename(
        {
            "nama_promo": "promo_nama",
            "tipe_promo": "promo_tipe",
            "diskon_persen": "promo_diskon_persen",
            "bulan_mulai": "promo_bulan_mulai",
            "bulan_akhir": "promo_bulan_akhir",
        }
    )

    df = (
        sh.join(cust, on="customer_id", how="left")
        .join(cour, on="courier_id", how="left")
        .join(hubs, on="hub_id", how="left")
        .join(pkgs, on="package_id", how="left")
        .join(promos, on="promo_id", how="left")
    )
    del sh, cust, cour, hubs, pkgs, promos
    gc.collect()

    df = df.with_columns(
        [
            pl.col("promo_diskon_persen").fill_null(0.0),
            pl.col("promo_bulan_mulai").fill_null(0),
            pl.col("promo_bulan_akhir").fill_null(0),
            pl.col("promo_nama").fill_null("TANPA_PROMO"),
            pl.col("promo_tipe").fill_null("TANPA_PROMO"),
        ]
    )

    two_pi = float(2.0 * np.pi)
    df = df.with_columns(
        [
            pl.col("volume_l").is_null().cast(pl.Float32).alias("volume_l_isna"),
            pl.col("cust_credit_score").is_null().cast(pl.Float32).alias("cust_credit_score_isna"),
            pl.col("cour_score").is_null().cast(pl.Float32).alias("cour_score_isna"),
            (pl.col("weight_kg") / (pl.col("pkg_max_weight_kg") + 1e-3)).alias("weight_to_pkg_max"),
            (pl.col("weight_kg") > pl.col("pkg_max_weight_kg")).cast(pl.Float32).alias("is_over_pkg_max_weight"),
            (pl.col("weight_kg") / (pl.col("cour_kapasitas_kg") + 1e-3)).alias("weight_to_cour_cap"),
            (pl.col("berat_volumetrik") - pl.col("weight_kg")).alias("volumetric_diff"),
            (pl.col("berat_volumetrik") / (pl.col("weight_kg") + 1e-3)).alias("volumetric_ratio"),
            (pl.col("weight_kg") / (pl.col("volume_l") + 1e-2)).alias("pkg_density"),
            pl.col("declared_value").cast(pl.Float64).log1p().alias("declared_value_log"),
            (pl.col("declared_value") / (pl.col("weight_kg") + 1e-2)).alias("value_per_kg"),
            (pl.col("declared_value") / (pl.col("qty_items") + 1e-2)).alias("value_per_item"),
            ((pl.col("insurance_opt") == 0).cast(pl.Float32) * pl.col("declared_value").cast(pl.Float64).log1p()).alias("uninsured_log_val"),
            (pl.col("pkg_fragile_score") * pl.col("distance_km")).alias("fragile_x_dist"),
            (pl.col("pkg_fragile_score") * pl.col("weight_kg")).alias("fragile_x_weight"),
            ((5.0 - pl.col("cour_score").fill_null(3.0)) * pl.col("pkg_fragile_score")).alias("cour_risk_x_fragile"),
            ((5.0 - pl.col("cour_score").fill_null(3.0)) * (1.0 + pl.col("distance_km") / 500.0)).alias("cour_risk_x_dist"),
            ((6.0 - pl.col("cust_address_quality")) * (pl.col("cust_complaint_index") + 0.05)).alias("addr_complaint_risk"),
            ((pl.col("flag_alamat_baru") + 0.5) * (pl.col("jumlah_catatan") + 0.5) / (pl.col("cust_address_quality") + 0.5)).alias("addr_notes_risk"),
            (pl.col("cust_credit_score").fill_null(560.0) * (1.0 - pl.col("cust_complaint_index"))).alias("cust_trust_score"),
            (pl.col("hub_density_index") * pl.col("hub_capacity_index")).alias("hub_congestion"),
            ((6.0 - pl.col("hub_automation_level")) * pl.col("hub_density_index")).alias("hub_manual_congestion"),
            ((6.0 - pl.col("hub_automation_level")) * pl.col("declared_value").cast(pl.Float64).log1p()).alias("hub_manual_x_val"),
            (pl.col("hub_jam_tutup") - pl.col("hub_jam_buka")).alias("hub_open_hours"),
            (pl.col("hub_region") == pl.col("dest_region")).cast(pl.Float32).alias("is_same_region"),
            ((pl.col("ship_hour") < pl.col("hub_jam_buka")) | (pl.col("ship_hour") >= pl.col("hub_jam_tutup"))).cast(pl.Float32).alias("ship_after_hub_hours"),
            (pl.col("kota_asal") == pl.col("kota_tujuan")).cast(pl.Float32).alias("is_same_city"),
            ((pl.col("is_cod") == 1) & (pl.col("pkg_cod_allowed") == 0)).cast(pl.Float32).alias("cod_policy_mismatch"),
            (pl.col("insurance_opt") != pl.col("pkg_insurance_default")).cast(pl.Float32).alias("insurance_diff_default"),
            (pl.col("distance_km") / (pl.col("pkg_estimasi_hari") + 1e-3)).alias("expected_km_per_day"),
            (
                pl.when(pl.col("promo_id") == "TANPA_PROMO")
                .then(1.0)
                .when(pl.col("promo_bulan_mulai") <= pl.col("promo_bulan_akhir"))
                .then(((pl.col("ship_month") >= pl.col("promo_bulan_mulai")) & (pl.col("ship_month") <= pl.col("promo_bulan_akhir"))).cast(pl.Float32))
                .otherwise(((pl.col("ship_month") >= pl.col("promo_bulan_mulai")) | (pl.col("ship_month") <= pl.col("promo_bulan_akhir"))).cast(pl.Float32))
            ).alias("promo_month_valid"),
            (pl.col("ship_month") * (two_pi / 12.0)).sin().alias("ship_month_sin"),
            (pl.col("ship_month") * (two_pi / 12.0)).cos().alias("ship_month_cos"),
            (pl.col("ship_hour") * (two_pi / 24.0)).sin().alias("ship_hour_sin"),
            (pl.col("ship_hour") * (two_pi / 24.0)).cos().alias("ship_hour_cos"),
            (pl.col("ship_dow") * (two_pi / 7.0)).sin().alias("ship_dow_sin"),
            (pl.col("ship_dow") * (two_pi / 7.0)).cos().alias("ship_dow_cos"),
        ]
    )

    df = df.drop(list(HIGH_CARD_ENTITY_IDS))
    cat_set = set(SHIPMENTS_CAT_COLS) | set(MASTER_CAT_COLS)
    return _downcast_polars_frame(df, cat_set)


def build_operational_trails_block(split_dir: Path) -> pl.DataFrame:
    """Aggregate 1-to-Many child tables (scan_events, route_segments, invoices) per shipment_id."""
    sh_meta = pl.read_csv(
        split_dir / "shipments.csv",
        columns=[ID_COL, "ship_month", "distance_km", "declared_value", "order_to_ship_hours"],
    )

    sc_agg = (
        pl.scan_csv(split_dir / "scan_events.csv")
        .group_by(ID_COL, maintain_order=True)
        .agg(
            [
                pl.len().alias("sc_n"),
                (pl.col("event_type") == "pickup").sum().alias("sc_n_pickup"),
                (pl.col("event_type") == "sortasi").sum().alias("sc_n_sortasi"),
                (pl.col("event_type") == "transit").sum().alias("sc_n_transit"),
                (pl.col("event_type") == "keluar_hub").sum().alias("sc_n_keluar_hub"),
                (pl.col("event_type") == "upaya_antar").sum().alias("sc_n_upaya_antar"),
                (pl.col("event_type") == "selesai").sum().alias("sc_n_selesai"),
                (pl.col("device_type") == "manual").sum().alias("sc_dev_manual"),
                (pl.col("device_type") == "pda").sum().alias("sc_dev_pda"),
                (pl.col("device_type") == "scanner").sum().alias("sc_dev_scanner"),
                (pl.col("device_type") == "gerbang_otomatis").sum().alias("sc_dev_gate"),
                pl.col("event_type").first().alias("sc_first_event"),
                pl.col("event_type").last().alias("sc_last_event"),
                pl.col("event_type").slice(-2, 1).first().alias("sc_second_last_event"),
                pl.col("device_type").last().alias("sc_last_device"),
                pl.col("gap_hours").last().alias("sc_last_gap"),
                pl.col("scan_quality").last().alias("sc_last_qual"),
                pl.col("is_manual").last().alias("sc_last_is_manual"),
                pl.col("gap_hours").sum().alias("sc_gap_sum"),
                pl.col("gap_hours").mean().alias("sc_gap_mean"),
                pl.col("gap_hours").std().fill_null(0.0).alias("sc_gap_std"),
                pl.col("gap_hours").max().alias("sc_gap_max"),
                pl.col("gap_hours").min().alias("sc_gap_min"),
                pl.col("gap_hours").filter(pl.col("event_type") == "upaya_antar").mean().fill_null(0.0).alias("sc_gap_upaya_mean"),
                pl.col("gap_hours").filter(pl.col("event_type") == "upaya_antar").max().fill_null(0.0).alias("sc_gap_upaya_max"),
                pl.col("gap_hours").filter(pl.col("event_type").is_in(["sortasi", "transit", "keluar_hub"])).sum().fill_null(0.0).alias("sc_gap_hub_sum"),
                pl.col("gap_hours").filter(pl.col("event_type").is_in(["sortasi", "transit", "keluar_hub"])).max().fill_null(0.0).alias("sc_gap_hub_max"),
                pl.col("scan_quality").mean().alias("sc_qual_mean"),
                pl.col("scan_quality").std().fill_null(0.0).alias("sc_qual_std"),
                pl.col("scan_quality").min().alias("sc_qual_min"),
                (pl.col("scan_quality") <= 2).sum().alias("sc_low_qual_cnt"),
                pl.col("scan_quality").filter(pl.col("event_type") == "upaya_antar").mean().fill_null(3.5).alias("sc_qual_upaya_mean"),
                pl.col("is_manual").sum().alias("sc_manual_sum"),
                pl.col("is_manual").mean().alias("sc_manual_rate"),
                pl.col("is_manual").filter(pl.col("event_type") == "upaya_antar").mean().fill_null(0.0).alias("sc_manual_upaya_rate"),
            ]
        )
        .with_columns(
            [
                (pl.col("sc_n_upaya_antar") / pl.col("sc_n")).alias("sc_upaya_ratio"),
                (pl.col("sc_n_pickup") / pl.col("sc_n")).alias("sc_pickup_ratio"),
                (pl.col("sc_low_qual_cnt") / pl.col("sc_n")).alias("sc_low_qual_rate"),
                (pl.col("sc_last_event") == "selesai").cast(pl.Float32).alias("sc_is_last_selesai"),
                (pl.col("sc_n_upaya_antar") >= 2).cast(pl.Float32).alias("sc_multi_upaya"),
                (pl.col("sc_gap_max") / (pl.col("sc_gap_mean") + 1e-3)).alias("sc_gap_spike_ratio"),
            ]
        )
        .collect()
    )

    rt_agg = (
        pl.scan_csv(split_dir / "route_segments.csv")
        .sort([ID_COL, "urutan"])
        .with_columns(
            [
                (pl.col("jarak_segmen_km") / (pl.col("durasi_jam") + 0.05)).alias("seg_speed_kmh"),
                (pl.col("biaya_segmen") / (pl.col("jarak_segmen_km") + 0.1)).alias("seg_cost_per_km"),
            ]
        )
        .group_by(ID_COL)
        .agg(
            [
                pl.len().alias("rt_n"),
                pl.col("moda").n_unique().alias("rt_n_moda"),
                pl.col("moda").first().alias("rt_first_moda"),
                pl.col("moda").last().alias("rt_last_moda"),
                (pl.col("moda") == "darat").sum().alias("rt_n_darat"),
                (pl.col("moda") == "udara").sum().alias("rt_n_udara"),
                (pl.col("moda") == "laut").sum().alias("rt_n_laut"),
                (pl.col("moda") == "kereta").sum().alias("rt_n_kereta"),
                pl.col("jarak_segmen_km").filter(pl.col("moda") == "darat").sum().fill_null(0.0).alias("rt_km_darat"),
                pl.col("jarak_segmen_km").filter(pl.col("moda") == "udara").sum().fill_null(0.0).alias("rt_km_udara"),
                pl.col("jarak_segmen_km").filter(pl.col("moda") == "laut").sum().fill_null(0.0).alias("rt_km_laut"),
                pl.col("jarak_segmen_km").filter(pl.col("moda") == "kereta").sum().fill_null(0.0).alias("rt_km_kereta"),
                pl.col("durasi_jam").sum().fill_null(0.0).alias("rt_dur_sum"),
                pl.col("durasi_jam").mean().alias("rt_dur_mean"),
                pl.col("durasi_jam").max().alias("rt_dur_max"),
                pl.col("durasi_jam").min().alias("rt_dur_min"),
                pl.col("durasi_jam").std().fill_null(0.0).alias("rt_dur_std"),
                pl.col("durasi_jam").null_count().alias("rt_dur_nulls"),
                pl.col("seg_speed_kmh").mean().alias("rt_speed_mean"),
                pl.col("seg_speed_kmh").min().alias("rt_speed_min"),
                pl.col("seg_speed_kmh").max().alias("rt_speed_max"),
                pl.col("biaya_segmen").sum().alias("rt_cost_sum"),
                pl.col("biaya_segmen").mean().alias("rt_cost_mean"),
                pl.col("seg_cost_per_km").mean().alias("rt_cost_km_mean"),
                pl.col("jarak_segmen_km").max().alias("rt_dist_max"),
                pl.col("jarak_segmen_km").min().alias("rt_dist_min"),
            ]
        )
        .with_columns(
            [
                (pl.col("rt_n_moda") > 1).cast(pl.Float32).alias("rt_is_multimodal"),
                (pl.col("rt_dur_nulls") > 0).cast(pl.Float32).alias("rt_has_dur_null"),
            ]
        )
        .collect()
    )

    inv_agg = (
        pl.scan_csv(split_dir / "invoices.csv")
        .join(sh_meta.lazy().select([ID_COL, "ship_month"]), on=ID_COL, how="left")
        .with_columns([((pl.col("issued_month") - pl.col("ship_month") + 12) % 12).alias("inv_month_lag")])
        .group_by(ID_COL)
        .agg(
            [
                pl.len().alias("inv_n"),
                (pl.col("invoice_type") == "klaim").sum().alias("inv_n_klaim"),
                (pl.col("invoice_type") == "langganan").sum().alias("inv_n_langganan"),
                (pl.col("invoice_type") == "pengiriman").sum().alias("inv_n_pengiriman"),
                (pl.col("payment_status") == "lunas").sum().alias("inv_pay_lunas"),
                (pl.col("payment_status") == "tertunda").sum().alias("inv_pay_tertunda"),
                (pl.col("payment_status") == "gagal").sum().alias("inv_pay_gagal"),
                pl.col("is_penalty").sum().alias("inv_penalty_sum"),
                pl.col("days_to_pay").max().alias("inv_days_max"),
                pl.col("days_to_pay").mean().alias("inv_days_mean"),
                pl.col("inv_month_lag").max().alias("inv_month_lag_max"),
                (pl.col("inv_month_lag") > 0).sum().alias("inv_delayed_month_cnt"),
                pl.col("amount").sum().alias("inv_amt_sum"),
                pl.col("amount").max().alias("inv_amt_max"),
                pl.col("amount").filter(pl.col("invoice_type") == "klaim").sum().fill_null(0.0).alias("inv_klaim_amt"),
                pl.col("amount").filter(pl.col("invoice_type") != "klaim").sum().fill_null(0.0).alias("inv_base_amt"),
                pl.col("discount").sum().fill_null(0.0).alias("inv_disc_sum"),
                pl.col("discount").null_count().alias("inv_disc_nulls"),
                pl.col("tax").sum().alias("inv_tax_sum"),
                pl.col("days_to_pay").filter(pl.col("invoice_type") == "klaim").max().fill_null(-1).alias("inv_klaim_days"),
                pl.col("payment_status").filter(pl.col("invoice_type") == "klaim").first().fill_null("NONE").alias("inv_klaim_pay_status"),
            ]
        )
        .with_columns(
            [
                (pl.col("inv_amt_sum") - pl.col("inv_disc_sum") + pl.col("inv_tax_sum")).alias("inv_net_total"),
                (pl.col("inv_disc_sum") / (pl.col("inv_amt_sum") + 1.0)).alias("inv_disc_rate"),
            ]
        )
        .collect()
    )

    trails = (
        sh_meta.join(sc_agg, on=ID_COL, how="left")
        .join(rt_agg, on=ID_COL, how="left")
        .join(inv_agg, on=ID_COL, how="left")
        .with_columns(
            [
                (pl.col("distance_km") / (pl.col("rt_dur_sum") + 0.1)).alias("rt_overall_speed_kmh"),
                (pl.col("order_to_ship_hours") + pl.col("sc_gap_sum") + pl.col("rt_dur_sum")).alias("total_lifecycle_hours"),
                (pl.col("sc_gap_sum") / (pl.col("rt_dur_sum") + 1.0)).alias("scan_gap_to_route_dur"),
                (pl.col("rt_cost_sum") / (pl.col("distance_km") + 1.0)).alias("route_cost_per_ship_km"),
                (pl.col("inv_klaim_amt") / (pl.col("declared_value") + 1.0)).alias("klaim_amt_to_declared"),
                (pl.col("inv_base_amt") / (pl.col("declared_value") + 1.0)).alias("base_amt_to_declared"),
            ]
        )
        .drop(["ship_month", "distance_km", "declared_value", "order_to_ship_hours"])
    )
    del sh_meta, sc_agg, rt_agg, inv_agg
    gc.collect()

    cat_set = set(RELATIONAL_CAT_COLS)
    return _downcast_polars_frame(trails, cat_set)


def _get_or_build_block(
    block_name: str,
    builder_fn,
    split_dir: Path,
    split_tag: str,
    use_cache: bool,
    *args,
) -> pl.DataFrame:
    cache_path = CACHE_DIR / f"{split_tag}_{block_name}.parquet"
    if use_cache and cache_path.exists():
        return pl.read_parquet(cache_path)
    df_blk = builder_fn(split_dir, *args)
    if use_cache:
        df_blk.write_parquet(cache_path)
    return df_blk


def prepare_feature_parquets(
    feature_set: str = "relational",
    use_cache: bool = True,
) -> Tuple[Path, Path, list[str], list[str]]:
    """Build or load cached train/test feature parquets for low-RAM fold streaming.

    Returns (train_parquet_path, test_parquet_path, num_cols, cat_cols).
    """
    if feature_set not in ("baseline", "master", "relational"):
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    tr_out = CACHE_DIR / f"train_{feature_set}.parquet"
    te_out = CACHE_DIR / f"test_{feature_set}.parquet"

    if use_cache and tr_out.exists() and te_out.exists():
        schema = pl.scan_parquet(tr_out).collect_schema()
        cols = [c for c in schema.names() if c != ID_COL]
        cat_cols = [c for c in cols if schema[c] == pl.String]
        num_cols = [c for c in cols if c not in cat_cols]
        return tr_out, te_out, num_cols, cat_cols

    def _assemble_split(split_dir: Path, split_tag: str, is_train: bool) -> pl.DataFrame:
        if feature_set == "baseline":
            sample_cols = pl.read_csv(TEST_DIR / "shipments.csv", n_rows=1).columns
            feat_cols = [c for c in sample_cols if c != ID_COL and c not in HIGH_CARD_ENTITY_IDS]
            df = pl.read_csv(split_dir / "shipments.csv", columns=[ID_COL] + feat_cols)
            df = _downcast_polars_frame(df, set(SHIPMENTS_CAT_COLS))
        else:
            df = _get_or_build_block("master", build_master_block, split_dir, split_tag, use_cache, is_train)
            if feature_set == "relational":
                trails = _get_or_build_block("trails", build_operational_trails_block, split_dir, split_tag, use_cache)
                df = df.join(trails, on=ID_COL, how="left")
                del trails
                gc.collect()
                df = df.with_columns(
                    [
                        (pl.col("rt_dur_sum") / (pl.col("pkg_estimasi_hari") * 24.0 + 1.0)).alias("dur_vs_pkg_estimasi"),
                        (pl.col("rt_cost_sum") / (pl.col("pkg_biaya_dasar") + 1.0)).alias("rt_cost_vs_pkg_base"),
                    ]
                )
                df = _downcast_polars_frame(df, set(SHIPMENTS_CAT_COLS) | set(MASTER_CAT_COLS) | set(RELATIONAL_CAT_COLS))

        raw_ids = pl.read_csv(split_dir / "shipments.csv", columns=[ID_COL])[ID_COL]
        assert (df[ID_COL] == raw_ids).all(), f"{split_tag} ID alignment drift!"
        return df

    tr_df = _assemble_split(TRAIN_DIR, "train", True)
    tr_df.write_parquet(tr_out)
    cols = [c for c in tr_df.columns if c != ID_COL]
    cat_cols = [c for c in cols if tr_df[c].dtype == pl.String]
    num_cols = [c for c in cols if c not in cat_cols]
    del tr_df
    gc.collect()

    te_df = _assemble_split(TEST_DIR, "test", False)
    te_df.write_parquet(te_out)
    del te_df
    gc.collect()

    return tr_out, te_out, num_cols, cat_cols
