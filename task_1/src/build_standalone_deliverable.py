"""Generate the 100% Standalone, Self-Contained Google Drive Deliverable Package for Task 1.

Creates `task_1/deliverable_drive/` containing ONLY:
  - `EnteYakin?_Task1_Notebook.ipynb` (Standalone: embeds full FE, Training under `if RUN_TRAINING:`, and Inference)
  - `requirements.txt` (exact package versions verified in environment)
  - `README_PANITIA.md` (concise jury reproduction guide)
  - `models/` (exact 5 trained models + `final_champion_A.pkl` + `cat_v07_entity_folds/*.cbm`)

No `shared/` or `task_1/src/` dependency is required to run `EnteYakin?_Task1_Notebook.ipynb`!
"""

from __future__ import annotations

import shutil
from pathlib import Path

import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parents[2]
TASK_DIR = ROOT_DIR / "task_1"
MODELS_SRC_DIR = TASK_DIR / "artifacts" / "models"
OUT_DIR = TASK_DIR / "deliverable_drive"
NB_NAME = "EnteYakin?_Task1_Notebook.ipynb"


def _copy_models() -> None:
    dst_models = OUT_DIR / "models"
    dst_models.mkdir(parents=True, exist_ok=True)
    files = [
        "final_champion_A.pkl",
        "lgb_v05_entity_v2.pkl",
        "lgb_v09_lgb_et.pkl",
        "xgb_v06_entity.pkl",
        "cat_v07_entity.pkl",
        "nn_v08_resnet.pt",
    ]
    for fn in files:
        src = MODELS_SRC_DIR / fn
        dst = dst_models / fn
        if not src.exists():
            raise FileNotFoundError(f"Missing model artifact: {src}")
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

    src_cbm_dir = MODELS_SRC_DIR / "cat_v07_entity_folds"
    dst_cbm_dir = dst_models / "cat_v07_entity_folds"
    dst_cbm_dir.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        src = src_cbm_dir / f"fold{f}.cbm"
        dst = dst_cbm_dir / f"fold{f}.cbm"
        if not src.exists():
            raise FileNotFoundError(f"Missing CatBoost fold file: {src}")
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)


def _write_requirements_and_readme() -> None:
    req = "\n".join(
        [
            "numpy==2.5.5",
            "pandas==3.1.1",
            "polars==2.1.0",
            "scikit-learn==1.9.1",
            "lightgbm==4.7.0",
            "xgboost==3.4.1",
            "catboost==1.2.10",
            "torch==2.15.0",
            "scipy==1.18.1",
        ]
    ) + "\n"
    (OUT_DIR / "requirements.txt").write_text(req, encoding="utf-8")

    readme = """# Datavidia Arkavidia 11.0 — Task 1 Deliverable (`EnteYakin?`)

## Isi Folder Deliverable
- `EnteYakin?_Task1_Notebook.ipynb` — Notebook lengkap (*standalone / self-contained*, mencakup pemrosesan data, pembuatan fitur, kode training di bawah `if RUN_TRAINING:`, dan inferensi tanpa train ulang dengan default `RUN_TRAINING = False`).
- `requirements.txt` — Versi library Python yang digunakan (`Python 3.12.8`).
- `models/` — Bobot model terlatih (25 fold model dari 4 famili + konfigurasi ensemble):
  - `final_champion_A.pkl`
  - `lgb_v05_entity_v2.pkl`
  - `lgb_v09_lgb_et.pkl`
  - `xgb_v06_entity.pkl`
  - `cat_v07_entity.pkl` + `cat_v07_entity_folds/fold0.cbm .. fold4.cbm`
  - `nn_v08_resnet.pt`

## Cara Menjalankan Inferensi Tanpa Train Ulang (`RUN_TRAINING = False`)
1. Pastikan dependensi pada `requirements.txt` terpasang (`pip install -r requirements.txt`).
2. Letakkan folder dataset Task 1 (`train/`, `test/`, `sample_submission.csv`) di folder `data/` sejajar dengan notebook (atau di `task_1/data/` / `/kaggle/input/...`).
3. Buka `EnteYakin?_Task1_Notebook.ipynb` dan pastikan `RUN_TRAINING = False` (sudah default).
4. Klik **Restart & Run All**. Notebook akan otomatis membangun fitur deterministik dari data mentah (bila cache belum ada), memuat seluruh bobot pada `models/`, dan menghasilkan `submission.csv` (`362,245` baris) yang **100% identik** dengan submisi final Kaggle (`0.60574`).
"""
    (OUT_DIR / "README_PANITIA.md").write_text(readme, encoding="utf-8")


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    # -------------------------------------------------------------------------
    # Cell 0: Title, Compliance & Dependency/Execution Guide (Markdown)
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "# Datavidia Arkavidia 11.0 — Task 1: Shipment Logistic Classification (`EnteYakin?`)\n\n"
            "Notebook **standalone (*self-contained*)** resmi untuk Task 1 (Klasifikasi 7 Kelas `status_penanganan`, metrik **Macro F1-Score**).\n\n"
            "## Ringkasan Kepatuhan Aturan & Reproduksibilitas\n"
            "- **Mode Default (`RUN_TRAINING = False`)**: Berjalan langsung untuk inferensi menggunakan bobot terlatih pada folder `models/` **tanpa melatih ulang model dari awal** dan menghasilkan `submission.csv` (`362,245` baris) yang **100% identik** dengan submisi final Kaggle.\n"
            "- **Kode Training Lengkap Tersedia**: Seluruh pemrosesan data, penggabungan 9 tabel relasional, pembuatan 272 fitur (*strictly in-fold*), pelatihan ke-5 model (`LightGBM`, `LightGBM-ExtraTrees`, `XGBoost`, `CatBoost`, `PyTorch Tabular ResNet-MLP`), ensembling, dan kalibrasi post-processing tertulis penuh di notebook ini (blok pelatihan berada di bawah `if RUN_TRAINING:`).\n"
            "- **Bebas AutoML & LLM**: Seluruh model dibangun dan dilatih eksplisit dengan library ML/DL standar (`SEED = 42`).\n"
            "- **Validasi Bebas Kebocoran**: Menggunakan **5-Fold Composite `StratifiedKFold(status_penanganan + ship_month)`** (Nested 5-Fold OOF Macro F1 = **`0.62446`**).\n\n"
            "## Dependensi & Versi Lingkungan\n"
            "| Paket | Versi Teruji |\n"
            "| :--- | :--- |\n"
            "| Python | `3.12.8` |\n"
            "| `numpy` | `2.5.5` |\n"
            "| `pandas` | `3.1.1` |\n"
            "| `polars` | `2.1.0` |\n"
            "| `scikit-learn` | `1.9.1` |\n"
            "| `lightgbm` | `4.7.0` |\n"
            "| `xgboost` | `3.4.1` |\n"
            "| `catboost` | `1.2.10` |\n"
            "| `torch` | `2.15.0` |\n"
            "| `scipy` | `1.18.1` |\n\n"
            "Instalasi cepat: `pip install -r requirements.txt`\n\n"
            "## Panduan Langkah-demi-Langkah Penyelenggara\n"
            "1. Pastikan folder `models/` (berisi `final_champion_A.pkl`, `lgb_v05_entity_v2.pkl`, `lgb_v09_lgb_et.pkl`, `xgb_v06_entity.pkl`, `cat_v07_entity.pkl`, `cat_v07_entity_folds/fold0..4.cbm`, `nn_v08_resnet.pt`) berada sejajar dengan notebook (atau pada `task_1/artifacts/models/`).\n"
            "2. Pastikan dataset kompetisi Task 1 (`train/`, `test/`, `sample_submission.csv`) tersedia di `./data/` (atau `./task_1/data/`, `/kaggle/input/...`, atau atur `CUSTOM_DATA_DIR`).\n"
            "3. Biarkan `RUN_TRAINING = False` (default) dan jalankan **Kernel -> Restart & Run All**. File prediksi final akan diekspor ke `./submission.csv`."
        )
    )

    # -------------------------------------------------------------------------
    # Cell 1: Setup, Seeding, Path Discovery & Cross-Platform Model Compatibility
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_code_cell(
            """import gc
import os
import pathlib
import pickle
import random
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# ==============================================================================
# KONFIGURASI WAJIB: Default Inference-Only Tanpa Train Ulang
# ==============================================================================
RUN_TRAINING = False
SEED = 42
CUSTOM_DATA_DIR = None    # Opsional: isi Path(...) jika dataset berada di lokasi kustom
CUSTOM_MODELS_DIR = None  # Opsional: isi Path(...) jika folder model berada di lokasi kustom

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "8")

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def seed_everything(seed: int = SEED, deterministic_torch: bool = True) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


seed_everything(SEED)


@contextmanager
def timer(name: str) -> Iterator[None]:
    t0 = time.perf_counter()
    print(f"[TIMER] Start: {name}", flush=True)
    try:
        yield
    finally:
        print(f"[TIMER] Done : {name} ({time.perf_counter() - t0:.2f}s)", flush=True)


# Resolusi otomatis direktori kerja, dataset, dan model (lokal, Drive, Colab, Kaggle)
_CWD = Path.cwd().resolve()


def _find_data_dir() -> Path:
    if CUSTOM_DATA_DIR is not None:
        p = Path(CUSTOM_DATA_DIR).resolve()
        if (p / "sample_submission.csv").exists():
            return p
    cands = [
        _CWD / "data",
        _CWD / "task_1" / "data",
        _CWD.parent / "data",
        _CWD.parent.parent / "data",
        _CWD.parent.parent / "task_1" / "data",
    ]
    if (_CWD / "train" / "shipments.csv").exists() and (_CWD / "sample_submission.csv").exists():
        return _CWD
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for sub in sorted(kaggle_in.iterdir()):
            cands.extend([sub, sub / "data", sub / "task_1" / "data"])
    for c in cands:
        if (c / "train" / "shipments.csv").exists() and (c / "test" / "shipments.csv").exists():
            return c.resolve()
    raise FileNotFoundError(
        f"Dataset Task 1 (train/, test/, sample_submission.csv) tidak ditemukan dari {_CWD}. "
        "Letakkan folder 'data/' sejajar dengan notebook atau setel CUSTOM_DATA_DIR."
    )


def _find_models_dir() -> Path:
    if CUSTOM_MODELS_DIR is not None:
        p = Path(CUSTOM_MODELS_DIR).resolve()
        if (p / "final_champion_A.pkl").exists():
            return p
    cands = [
        _CWD / "models",
        _CWD / "artifacts" / "models",
        _CWD / "task_1" / "artifacts" / "models",
        _CWD.parent / "artifacts" / "models",
        _CWD.parent / "models",
        _CWD.parent.parent / "artifacts" / "models",
        _CWD.parent.parent / "models",
        _CWD,
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for sub in sorted(kaggle_in.iterdir()):
            cands.extend([sub, sub / "models", sub / "task_1" / "artifacts" / "models"])
    for c in cands:
        if (c / "final_champion_A.pkl").exists():
            return c.resolve()
    raise FileNotFoundError(
        f"Folder model berisi 'final_champion_A.pkl' tidak ditemukan dari {_CWD}. "
        "Letakkan folder 'models/' sejajar dengan notebook atau setel CUSTOM_MODELS_DIR."
    )


DATA_DIR = _find_data_dir()
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"
MODELS_DIR = _find_models_dir()

# Direktori kerja/cache yang writable
if (_CWD / "task_1" / "artifacts").exists():
    ARTIFACTS_DIR = _CWD / "task_1" / "artifacts"
elif _CWD.name == "notebooks" and (_CWD.parent / "artifacts").exists():
    ARTIFACTS_DIR = _CWD.parent / "artifacts"
elif os.access(_CWD, os.W_OK):
    ARTIFACTS_DIR = _CWD / "artifacts_cache"
else:
    ARTIFACTS_DIR = Path("/kaggle/working/artifacts_cache")

CACHE_DIR = ARTIFACTS_DIR / "cache"
ENTITY_CACHE_DIR = CACHE_DIR / "entity_oof_v2"
OOF_DIR = ARTIFACTS_DIR / "oof"
PREDS_DIR = ARTIFACTS_DIR / "preds"
FOLDS_PATH = ARTIFACTS_DIR / "folds.parquet"
for _d in (ARTIFACTS_DIR, CACHE_DIR, ENTITY_CACHE_DIR, OOF_DIR, PREDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SUBMISSION_OUT_PATH = (_CWD / "submission.csv") if os.access(_CWD, os.W_OK) else (PREDS_DIR / "submission.csv")

N_FOLDS = 5
INNER_SPLITS = 10
NUM_CLASSES = 7
ID_COL = "shipment_id"
TARGET_COL = "status_penanganan"
TARGET_CLASSES = (
    "normal",
    "konfirmasi_alamat",
    "tertunda_operasional",
    "gagal_antar_awal",
    "retur_pengirim",
    "rusak_perjalanan",
    "klaim_hilang",
)
LABEL2ID = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
ID2LABEL = {idx: label for idx, label in enumerate(TARGET_CLASSES)}

print(f"Python       : {sys.version.split()[0]} | numpy={np.__version__} | polars={pl.__version__}")
print(f"Libraries    : lgb={lgb.__version__} | xgb={xgb.__version__} | cat={cb.__version__} | torch={torch.__version__}")
print(f"RUN_TRAINING : {RUN_TRAINING} | SEED = {SEED}")
print(f"DATA_DIR     : {DATA_DIR}")
print(f"MODELS_DIR   : {MODELS_DIR}")
print(f"OUT_CSV      : {SUBMISSION_OUT_PATH}")"""
        )
    )

    # -------------------------------------------------------------------------
    # Cell 2: Full Data Processing, Table Joins, Feature Engineering, & Leakage-Free Encoders
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Pemrosesan Data, Penggabungan 9 Tabel, & Feature Engineering (*Strictly In-Fold*)\n\n"
            "Pipeline membangun **272 fitur bersih** dari ke-9 tabel relasional (`shipments`, `customers`, `couriers`, `hubs`, `service_packages`, `promotions`, `scan_events`, `route_segments`, `invoices`):\n"
            "1. **Master Joins & Domain Ratios**: Rasio berat terhadap kapasitas paket/kurir, risiko alamat & nilai barang tidak diasuransikan, kepadatan & tingkat otomasi hub, validitas promo, dan fitur siklis waktu.\n"
            "2. **Agregasi Jejak Operasional**: Statistik per `shipment_id` untuk `scan_events` (`upaya_antar`, `is_manual`, `scan_quality`, `gap_hours`), `route_segments` (jumlah moda, kecepatan & biaya segmen, durasi vs estimasi), serta `invoices` (klaim & keterlambatan bayar).\n"
            "3. **Feature Pruning**: Menghapus 6 kolom decoy Gaussian $\\mathcal{N}(50, 12^2)$ (`MI ≈ 0`), fitur zero-split, dan kategori nominal kardinalitas tinggi yang rentan *overfit*.\n"
            "4. **10-Fold Subtraction Inner-OOF Entity Target Encoding & Behavioral Profiles**: Encoding untuk `customer_id`, `courier_id`, `hub_id`, `(hub_id, ship_month)`, dan `package_id` dihitung **secara ketat hanya di dalam `train_fold`** tanpa kebocoran target."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """HIGH_CARD_ENTITY_IDS = ("customer_id", "courier_id", "hub_id")

SHIPMENTS_CAT_COLS = (
    "package_id", "promo_id", "channel", "pickup_type",
    "goods_category", "dest_region", "kota_asal", "kota_tujuan",
)
MASTER_CAT_COLS = (
    "cust_region", "cust_segment", "cust_preferred_payment", "cust_loyalty_tier",
    "cust_kota_tipe", "cust_metode_notifikasi", "cour_vehicle_type",
    "cour_contract_type", "cour_shift_code", "hub_region", "hub_type",
    "pkg_speed_class", "pkg_handling_class", "promo_nama", "promo_tipe",
)
RELATIONAL_CAT_COLS = (
    "sc_first_event", "sc_last_event", "sc_second_last_event",
    "sc_last_device", "rt_first_moda", "rt_last_moda", "inv_klaim_pay_status",
)
DECOY_AND_NOISE_COLS = (
    "skor_prioritas_kirim", "indeks_rute_sekunder", "faktor_muatan_internal",
    "varian_cuaca_rute", "indeks_waktu_proses", "skor_kualitas_cek",
    "cod_policy_mismatch", "sc_first_event", "volume_l_isna", "cour_score_isna",
    "inv_disc_nulls", "inv_delayed_month_cnt", "promo_tipe", "is_promo",
    "is_over_pkg_max_weight", "sc_is_last_selesai",
)
HIGH_VAR_NOMINAL_CATS = ("kota_asal", "kota_tujuan", "package_id", "promo_id")


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


def validate_submission(
    sub_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    valid_labels: tuple[str, ...] | list[str] | None = None,
) -> None:
    assert len(sub_df) == len(sample_sub_df), f"Row count mismatch: {len(sub_df)} vs {len(sample_sub_df)}"
    assert list(sub_df.columns) == list(sample_sub_df.columns), f"Column mismatch: {list(sub_df.columns)}"
    assert (sub_df.iloc[:, 0].values == sample_sub_df.iloc[:, 0].values).all(), "ID alignment mismatch!"
    assert not sub_df.isna().any().any(), "NaN detected in predictions!"
    if valid_labels is not None:
        invalid = set(sub_df[sub_df.columns[1]].unique()) - set(valid_labels)
        assert not invalid, f"Invalid predicted labels detected: {invalid}"


class InFoldFeatureTransformer:
    \"\"\"Strictly in-fold Polars-native ordinal encoder returning contiguous float32 arrays.\"\"\"

    def __init__(self, num_cols: list[str], cat_cols: list[str]) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.feature_names = self.num_cols + self.cat_cols
        self.cat_mappings: dict[str, dict[str, float]] = {}

    def fit(self, df: pl.DataFrame) -> "InFoldFeatureTransformer":
        self.cat_mappings = {}
        for c in self.cat_cols:
            uniq_vals = sorted(v for v in df[c].drop_nulls().unique().to_list() if v != "__MISSING__")
            mapping: dict[str, float] = {val: float(idx) for idx, val in enumerate(uniq_vals)}
            mapping["__MISSING__"] = -2.0
            self.cat_mappings[c] = mapping
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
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
        return self.fit(df).transform(df)


def _downcast_polars_frame(df: pl.DataFrame, cat_cols: set[str]) -> pl.DataFrame:
    exprs = []
    for c in df.columns:
        if c == ID_COL:
            exprs.append(pl.col(c).cast(pl.String))
        elif c in cat_cols or df[c].dtype == pl.String or df[c].dtype == pl.Categorical:
            exprs.append(pl.col(c).fill_null("__MISSING__").cast(pl.String))
        else:
            exprs.append(pl.col(c).cast(pl.Float32))
    return df.with_columns(exprs)


def build_master_block(split_dir: Path, is_train: bool) -> pl.DataFrame:
    \"\"\"Join shipments dengan 5 tabel master & fitur interaksi domain fisik/risiko.\"\"\"
    sh = pl.read_csv(split_dir / "shipments.csv")
    if is_train and TARGET_COL in sh.columns:
        sh = sh.drop(TARGET_COL)

    cust = pl.read_csv(split_dir / "customers.csv").rename({
        "region": "cust_region", "segment": "cust_segment", "tenure_months": "cust_tenure_months",
        "credit_score": "cust_credit_score", "is_business": "cust_is_business",
        "preferred_payment": "cust_preferred_payment", "loyalty_tier": "cust_loyalty_tier",
        "address_quality": "cust_address_quality", "complaint_index": "cust_complaint_index",
        "is_verified": "cust_is_verified", "kota_tipe": "cust_kota_tipe",
        "metode_notifikasi": "cust_metode_notifikasi", "tagihan_langganan": "cust_tagihan_langganan",
    })
    cour = pl.read_csv(split_dir / "couriers.csv").drop("hub_id").rename({
        "vehicle_type": "cour_vehicle_type", "experience_years": "cour_experience_years",
        "contract_type": "cour_contract_type", "courier_score": "cour_score",
        "shift_code": "cour_shift_code", "training_level": "cour_training_level",
        "jarak_domisili_hub_km": "cour_jarak_domisili_km",
        "kapasitas_muatan_kg": "cour_kapasitas_kg",
        "sertifikasi_hazardous": "cour_sertifikasi_hazardous",
    })
    hubs = pl.read_csv(split_dir / "hubs.csv").rename({
        "region": "hub_region", "hub_type": "hub_type", "automation_level": "hub_automation_level",
        "capacity_index": "hub_capacity_index", "density_index": "hub_density_index",
        "luas_gudang_m2": "hub_luas_gudang_m2", "jam_buka": "hub_jam_buka", "jam_tutup": "hub_jam_tutup",
    })
    pkgs = pl.read_csv(split_dir / "service_packages.csv").rename({
        "speed_class": "pkg_speed_class", "handling_class": "pkg_handling_class",
        "insurance_default": "pkg_insurance_default", "cod_allowed": "pkg_cod_allowed",
        "cost_multiplier": "pkg_cost_multiplier", "max_weight_kg": "pkg_max_weight_kg",
        "fragile_score": "pkg_fragile_score", "estimasi_hari": "pkg_estimasi_hari", "biaya_dasar": "pkg_biaya_dasar",
    })
    promos = pl.read_csv(split_dir / "promotions.csv").rename({
        "nama_promo": "promo_nama", "tipe_promo": "promo_tipe", "diskon_persen": "promo_diskon_persen",
        "bulan_mulai": "promo_bulan_mulai", "bulan_akhir": "promo_bulan_akhir",
    })

    df = (
        sh.join(cust, on="customer_id", how="left")
        .join(cour, on="courier_id", how="left")
        .join(hubs, on="hub_id", how="left")
        .join(pkgs, on="package_id", how="left")
        .join(promos, on="promo_id", how="left")
    )
    del sh, cust, cour, hubs, pkgs, promos
    gc.collect()

    two_pi = float(2.0 * np.pi)
    df = df.with_columns([
        pl.col("promo_diskon_persen").fill_null(0.0),
        pl.col("promo_bulan_mulai").fill_null(0),
        pl.col("promo_bulan_akhir").fill_null(0),
        pl.col("promo_nama").fill_null("TANPA_PROMO"),
        pl.col("promo_tipe").fill_null("TANPA_PROMO"),
    ]).with_columns([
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
            pl.when(pl.col("promo_id") == "TANPA_PROMO").then(1.0)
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
    ]).drop(list(HIGH_CARD_ENTITY_IDS))
    return _downcast_polars_frame(df, set(SHIPMENTS_CAT_COLS) | set(MASTER_CAT_COLS))


def build_operational_trails_block(split_dir: Path) -> pl.DataFrame:
    \"\"\"Agregasi tabel 1-to-Many (scan_events, route_segments, invoices) per shipment_id.\"\"\"
    sh_meta = pl.read_csv(
        split_dir / "shipments.csv",
        columns=[ID_COL, "ship_month", "distance_km", "declared_value", "order_to_ship_hours"],
    )
    sc_agg = (
        pl.scan_csv(split_dir / "scan_events.csv")
        .group_by(ID_COL, maintain_order=True)
        .agg([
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
        ])
        .with_columns([
            (pl.col("sc_n_upaya_antar") / pl.col("sc_n")).alias("sc_upaya_ratio"),
            (pl.col("sc_n_pickup") / pl.col("sc_n")).alias("sc_pickup_ratio"),
            (pl.col("sc_low_qual_cnt") / pl.col("sc_n")).alias("sc_low_qual_rate"),
            (pl.col("sc_last_event") == "selesai").cast(pl.Float32).alias("sc_is_last_selesai"),
            (pl.col("sc_n_upaya_antar") >= 2).cast(pl.Float32).alias("sc_multi_upaya"),
            (pl.col("sc_gap_max") / (pl.col("sc_gap_mean") + 1e-3)).alias("sc_gap_spike_ratio"),
        ])
        .collect()
    )
    rt_agg = (
        pl.scan_csv(split_dir / "route_segments.csv")
        .sort([ID_COL, "urutan"])
        .with_columns([
            (pl.col("jarak_segmen_km") / (pl.col("durasi_jam") + 0.05)).alias("seg_speed_kmh"),
            (pl.col("biaya_segmen") / (pl.col("jarak_segmen_km") + 0.1)).alias("seg_cost_per_km"),
        ])
        .group_by(ID_COL)
        .agg([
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
        ])
        .with_columns([
            (pl.col("rt_n_moda") > 1).cast(pl.Float32).alias("rt_is_multimodal"),
            (pl.col("rt_dur_nulls") > 0).cast(pl.Float32).alias("rt_has_dur_null"),
        ])
        .collect()
    )
    inv_agg = (
        pl.scan_csv(split_dir / "invoices.csv")
        .join(sh_meta.lazy().select([ID_COL, "ship_month"]), on=ID_COL, how="left")
        .with_columns([((pl.col("issued_month") - pl.col("ship_month") + 12) % 12).alias("inv_month_lag")])
        .group_by(ID_COL)
        .agg([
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
        ])
        .with_columns([
            (pl.col("inv_amt_sum") - pl.col("inv_disc_sum") + pl.col("inv_tax_sum")).alias("inv_net_total"),
            (pl.col("inv_disc_sum") / (pl.col("inv_amt_sum") + 1.0)).alias("inv_disc_rate"),
        ])
        .collect()
    )
    trails = (
        sh_meta.join(sc_agg, on=ID_COL, how="left")
        .join(rt_agg, on=ID_COL, how="left")
        .join(inv_agg, on=ID_COL, how="left")
        .with_columns([
            (pl.col("distance_km") / (pl.col("rt_dur_sum") + 0.1)).alias("rt_overall_speed_kmh"),
            (pl.col("order_to_ship_hours") + pl.col("sc_gap_sum") + pl.col("rt_dur_sum")).alias("total_lifecycle_hours"),
            (pl.col("sc_gap_sum") / (pl.col("rt_dur_sum") + 1.0)).alias("scan_gap_to_route_dur"),
            (pl.col("rt_cost_sum") / (pl.col("distance_km") + 1.0)).alias("route_cost_per_ship_km"),
            (pl.col("inv_klaim_amt") / (pl.col("declared_value") + 1.0)).alias("klaim_amt_to_declared"),
            (pl.col("inv_base_amt") / (pl.col("declared_value") + 1.0)).alias("base_amt_to_declared"),
        ])
        .drop(["ship_month", "distance_km", "declared_value", "order_to_ship_hours"])
    )
    del sh_meta, sc_agg, rt_agg, inv_agg
    gc.collect()
    return _downcast_polars_frame(trails, set(RELATIONAL_CAT_COLS))


def prepare_feature_parquets(feature_set: str = "relational", use_cache: bool = True):
    tr_out = CACHE_DIR / f"train_{feature_set}.parquet"
    te_out = CACHE_DIR / f"test_{feature_set}.parquet"
    if use_cache and tr_out.exists() and te_out.exists():
        schema = pl.scan_parquet(tr_out).collect_schema()
        cols = [c for c in schema.names() if c != ID_COL]
        cat_cols = [c for c in cols if schema[c] == pl.String]
        num_cols = [c for c in cols if c not in cat_cols]
        return tr_out, te_out, num_cols, cat_cols

    def _assemble_split(split_dir: Path, split_tag: str, is_train: bool) -> pl.DataFrame:
        df = build_master_block(split_dir, is_train)
        trails = build_operational_trails_block(split_dir)
        df = df.join(trails, on=ID_COL, how="left")
        del trails
        gc.collect()
        df = df.with_columns([
            (pl.col("rt_dur_sum") / (pl.col("pkg_estimasi_hari") * 24.0 + 1.0)).alias("dur_vs_pkg_estimasi"),
            (pl.col("rt_cost_sum") / (pl.col("pkg_biaya_dasar") + 1.0)).alias("rt_cost_vs_pkg_base"),
        ])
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


def generate_and_verify_folds(force: bool = False) -> pl.DataFrame:
    seed_everything(SEED)
    if FOLDS_PATH.exists() and not force:
        return pl.read_parquet(FOLDS_PATH)
    train_meta = pl.read_csv(TRAIN_DIR / "shipments.csv", columns=[ID_COL, "customer_id", "ship_month", TARGET_COL])
    strata = (train_meta[TARGET_COL].cast(pl.String) + "_" + train_meta["ship_month"].cast(pl.String)).to_numpy()
    target_ids = train_meta[TARGET_COL].replace_strict(LABEL2ID, return_dtype=pl.Int8)
    folds = np.full(len(train_meta), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros(len(train_meta)), strata)):
        folds[val_idx] = fold_idx
    folds_df = train_meta.with_columns([target_ids.alias("target_id"), pl.Series("fold", folds, dtype=pl.Int8)])
    folds_df.write_parquet(FOLDS_PATH)
    return folds_df


def _compute_totals(ref_df: pl.DataFrame, group_col: str, target_classes: tuple[int, ...], bhv_cols: list[str]) -> pl.DataFrame:
    agg_exprs: list[pl.Expr] = [pl.len().alias("_cnt")]
    for k in target_classes:
        agg_exprs.append(pl.col(f"_y{k}").sum().alias(f"_sy{k}"))
    for c in bhv_cols:
        agg_exprs.append(pl.col(c).sum().alias(f"_sb_{c}"))
    return ref_df.group_by(group_col).agg(agg_exprs)


def _encode_query_from_totals(
    query_df: pl.DataFrame, total_stats: pl.DataFrame, sub_stats: pl.DataFrame | None,
    group_col: str, prefix: str, priors: np.ndarray, col_means: dict[str, float],
    smooth_ms: list[tuple[str, float]], target_classes: tuple[int, ...],
    bhv_specs: list[tuple[str, float]], n_ref_rows: int,
) -> pl.DataFrame:
    q_joined = query_df.select([group_col]).join(total_stats, on=group_col, how="left")
    if sub_stats is not None:
        q_joined = q_joined.join(sub_stats, on=group_col, how="left", suffix="_sub")
        cnt_expr = (pl.col("_cnt").fill_null(0) - pl.col("_cnt_sub").fill_null(0)).cast(pl.Float32)
        sum_y_expr = {k: (pl.col(f"_sy{k}").fill_null(0.0) - pl.col(f"_sy{k}_sub").fill_null(0.0)).cast(pl.Float32) for k in target_classes}
        sum_b_expr = {c: (pl.col(f"_sb_{c}").fill_null(0.0) - pl.col(f"_sb_{c}_sub").fill_null(0.0)).cast(pl.Float32) for c, _ in bhv_specs}
    else:
        cnt_expr = pl.col("_cnt").fill_null(0).cast(pl.Float32)
        sum_y_expr = {k: pl.col(f"_sy{k}").fill_null(0.0).cast(pl.Float32) for k in target_classes}
        sum_b_expr = {c: pl.col(f"_sb_{c}").fill_null(0.0).cast(pl.Float32) for c, _ in bhv_specs}

    out_exprs: list[pl.Expr] = [(cnt_expr / float(n_ref_rows / 1_000_000.0)).alias(f"{prefix}_freq")]
    for tag, m_val in smooth_ms:
        denom = cnt_expr + float(m_val)
        for k in target_classes:
            out_exprs.append(((sum_y_expr[k] + float(m_val * priors[k])) / denom).alias(f"{prefix}{tag}_te_c{k}"))
    for c, m_bhv in bhv_specs:
        denom_b = cnt_expr + float(m_bhv)
        p_val = float(col_means[c])
        out_exprs.append(((sum_b_expr[c] + float(m_bhv * p_val)) / denom_b).alias(f"{prefix}_bhv_{c}"))
    return q_joined.select(out_exprs)


def build_or_load_fold_entity_features(
    fold_idx: int, folds: np.ndarray, y_true: np.ndarray,
    tr_pq: Path, te_pq: Path, use_cache: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    \"\"\"10-Fold Subtraction Inner-OOF Entity Target Encoding & Behavioral Profiles.\"\"\"
    c_tr = ENTITY_CACHE_DIR / f"fold{fold_idx}_tr.parquet"
    c_va = ENTITY_CACHE_DIR / f"fold{fold_idx}_va.parquet"
    c_te = ENTITY_CACHE_DIR / f"fold{fold_idx}_te.parquet"
    if use_cache and c_tr.exists() and c_va.exists() and c_te.exists():
        return pl.read_parquet(c_tr), pl.read_parquet(c_va), pl.read_parquet(c_te)

    tr_ids = pl.read_csv(TRAIN_DIR / "shipments.csv", columns=["customer_id", "courier_id", "hub_id", "package_id", "ship_month"]).with_columns(
        (pl.col("hub_id") + "_" + pl.col("ship_month").cast(pl.String)).alias("hub_month")
    )
    te_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=["customer_id", "courier_id", "hub_id", "package_id", "ship_month"]).with_columns(
        (pl.col("hub_id") + "_" + pl.col("ship_month").cast(pl.String)).alias("hub_month")
    )
    bhv_col_names = [
        "sc_qual_mean", "sc_qual_min", "sc_manual_rate", "sc_gap_mean", "sc_n_upaya_antar",
        "rt_dur_sum", "rt_speed_mean", "inv_n_klaim", "inv_days_max", "inv_amt_sum",
        "jumlah_catatan", "flag_alamat_baru", "is_cod", "declared_value_log",
    ]
    tr_bhv = pl.read_parquet(tr_pq, columns=bhv_col_names)
    te_bhv = pl.read_parquet(te_pq, columns=bhv_col_names)
    y_exprs = [pl.Series(f"_y{k}", (y_true == k).astype(np.float32)) for k in range(NUM_CLASSES)]
    full_ref = pl.concat([tr_ids, tr_bhv], how="horizontal").with_columns([pl.Series("_fold", folds, dtype=pl.Int8)] + y_exprs)
    del tr_bhv
    gc.collect()

    all_classes = tuple(range(NUM_CLASSES))
    entity_specs = [
        ("courier_id", "cour", [("", 10.0)], all_classes, [
            ("sc_qual_mean", 10.0), ("sc_qual_min", 10.0), ("sc_manual_rate", 10.0),
            ("sc_gap_mean", 10.0), ("rt_dur_sum", 10.0), ("rt_speed_mean", 10.0), ("sc_n_upaya_antar", 10.0),
        ]),
        ("customer_id", "cust", [("", 4.0), ("_s12", 12.0)], all_classes, [
            ("sc_n_upaya_antar", 4.0), ("sc_manual_rate", 4.0), ("sc_qual_mean", 4.0),
            ("inv_n_klaim", 4.0), ("inv_days_max", 4.0), ("inv_amt_sum", 4.0),
            ("jumlah_catatan", 4.0), ("flag_alamat_baru", 4.0), ("is_cod", 4.0), ("declared_value_log", 4.0),
        ]),
        ("hub_id", "hub", [("", 20.0)], all_classes, [
            ("sc_gap_mean", 20.0), ("rt_dur_sum", 20.0), ("rt_speed_mean", 20.0),
            ("sc_qual_mean", 20.0), ("sc_manual_rate", 20.0),
        ]),
        ("hub_month", "hm", [("", 15.0)], (0, 2, 5, 6), [("sc_gap_mean", 15.0), ("rt_speed_mean", 15.0)]),
        ("package_id", "pkg", [("", 50.0)], all_classes, []),
    ]

    def _add_diffs(df_ent: pl.DataFrame, q_bhv: pl.DataFrame) -> pl.DataFrame:
        return df_ent.with_columns([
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
        ])

    outer_tr_mask = folds != fold_idx
    outer_tr_df = full_ref.filter(pl.col("_fold") != fold_idx)
    n_outer_tr = len(outer_tr_df)
    y_outer_tr = y_true[outer_tr_mask]
    inner_folds = np.zeros(n_outer_tr, dtype=np.int8)
    iskf = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 100 + fold_idx)
    for j, (_, val_j) in enumerate(iskf.split(np.zeros(n_outer_tr), y_outer_tr)):
        inner_folds[val_j] = j
    outer_tr_df = outer_tr_df.with_columns(pl.Series("_inner", inner_folds, dtype=pl.Int8))

    outer_totals = {grp: _compute_totals(outer_tr_df, grp, ct, [c for c, _ in bs]) for grp, _, _, ct, bs in entity_specs}
    outer_priors = np.array([float(outer_tr_df[f"_y{k}"].mean()) for k in range(NUM_CLASSES)], dtype=np.float64)
    outer_means = {c: float(outer_tr_df[c].mean()) for c in bhv_col_names}

    tr_parts = []
    for sub_j in range(INNER_SPLITS):
        sub_mask = inner_folds == sub_j
        sub_df = outer_tr_df.filter(pl.col("_inner") == sub_j)
        ref_only_df = outer_tr_df.filter(pl.col("_inner") != sub_j)
        n_ref_sub = len(ref_only_df)
        sub_priors = np.array([float(ref_only_df[f"_y{k}"].mean()) for k in range(NUM_CLASSES)], dtype=np.float64)
        sub_means = {c: float(ref_only_df[c].mean()) for c in bhv_col_names}
        del ref_only_df
        blocks = [
            _encode_query_from_totals(
                sub_df, outer_totals[g], _compute_totals(sub_df, g, ct, [c for c, _ in bs]),
                g, p, sub_priors, sub_means, sms, ct, bs, n_ref_sub,
            )
            for g, p, sms, ct, bs in entity_specs
        ]
        tr_parts.append((np.where(sub_mask)[0], _add_diffs(pl.concat(blocks, how="horizontal"), sub_df.select(bhv_col_names))))

    cols_order = tr_parts[0][1].columns
    tr_arr = np.empty((n_outer_tr, len(cols_order)), dtype=np.float32)
    for local_idx, part_df in tr_parts:
        tr_arr[local_idx] = part_df.to_numpy()
    full_tr_entity = pl.DataFrame({c: tr_arr[:, i] for i, c in enumerate(cols_order)})
    del tr_parts, tr_arr, outer_tr_df
    gc.collect()

    va_df = full_ref.filter(pl.col("_fold") == fold_idx)
    va_entity = _add_diffs(
        pl.concat([_encode_query_from_totals(va_df, outer_totals[g], None, g, p, outer_priors, outer_means, sms, ct, bs, n_outer_tr) for g, p, sms, ct, bs in entity_specs], how="horizontal"),
        va_df.select(bhv_col_names),
    )
    te_entity = _add_diffs(
        pl.concat([_encode_query_from_totals(te_ids, outer_totals[g], None, g, p, outer_priors, outer_means, sms, ct, bs, n_outer_tr) for g, p, sms, ct, bs in entity_specs], how="horizontal"),
        te_bhv,
    )
    if use_cache:
        full_tr_entity.write_parquet(c_tr)
        va_entity.write_parquet(c_va)
        te_entity.write_parquet(c_te)
    del full_ref, outer_totals, tr_ids, te_ids, te_bhv, va_df
    gc.collect()
    return full_tr_entity, va_entity, te_entity


with timer("Memastikan CV Folds & Parquet Fitur Relasional"):
    folds_pl = generate_and_verify_folds(force=False)
    folds = folds_pl["fold"].to_numpy()
    y_true = folds_pl["target_id"].to_numpy()
    del folds_pl
    gc.collect()
    tr_pq, te_pq, base_num_cols, base_cat_cols = prepare_feature_parquets("relational", use_cache=True)

print(f"Folds & Parquets siap: n_train={len(y_true):,d} | Base Num={len(base_num_cols)}, Cat={len(base_cat_cols)}")"""
        )
    )

    # -------------------------------------------------------------------------
    # Cell 3: Arsitektur Model (ResNet, Scaler), Cross-Platform Unpickler, & Kode Training Penuh (if RUN_TRAINING:)
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Arsitektur Model, Utilitas Unpickling Mandiri, & Pelatihan Penuh (`if RUN_TRAINING:`)\n\n"
            "Bagian ini mendefinisikan:\n"
            "- **PyTorch `TabularResNet` + `InFoldNumericScaler`** (*signed-log1p*, median imputation, in-fold standardization, entity embeddings + 2 Pre-Norm Residual Blocks).\n"
            "- **Shim Unpickler Lintas-Platform**: Mendaftarkan kelas `InFoldFeatureTransformer` & `InFoldNumericScaler` agar file `.pkl` / `.pt` dapat langsung dimuat tanpa membutuhkan folder `task_1/src/` eksternal, serta menangani `PosixPath` bila dijalankan di Windows.\n"
            "- **Pipeline Training Lengkap 5 Model (4 Famili Berbeda) + Log-Odds Blend + Power Calibration ($\\alpha = 0.85$) + Nested OOF Macro F1 Multiplier Optimizer** di bawah `if RUN_TRAINING:`."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """class InFoldNumericScaler:
    \"\"\"Strictly in-fold signed-log1p + median imputation + standardization + clipping.\"\"\"

    def __init__(self) -> None:
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.nan_cols: np.ndarray | None = None
        self.log_cols: np.ndarray | None = None

    def fit_transform(self, x_num: np.ndarray) -> np.ndarray:
        self.nan_cols = np.where(np.isnan(x_num).any(axis=0))[0]
        nan_ind = np.isnan(x_num[:, self.nan_cols]).astype(np.float32) if len(self.nan_cols) > 0 else None
        self.medians = np.nanmedian(x_num, axis=0).astype(np.float32)
        self.medians = np.where(np.isnan(self.medians), 0.0, self.medians)
        x = x_num.copy()
        nan_mask = np.isnan(x)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            x[rows, cols] = self.medians[cols]
        col_range = np.max(x, axis=0) - np.min(x, axis=0)
        self.log_cols = np.where(col_range > 50.0)[0]
        if len(self.log_cols) > 0:
            sub = x[:, self.log_cols]
            x[:, self.log_cols] = np.sign(sub) * np.log1p(np.abs(sub))
        self.means = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
        self.stds = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
        self.stds = np.where(self.stds < 1e-6, 1.0, self.stds)
        x = np.clip((x - self.means) / self.stds, -8.0, 8.0).astype(np.float32)
        if nan_ind is not None:
            x = np.hstack([x, nan_ind]).astype(np.float32, copy=False)
        return x

    def transform(self, x_num: np.ndarray) -> np.ndarray:
        assert self.medians is not None and self.means is not None and self.stds is not None
        assert self.nan_cols is not None and self.log_cols is not None
        nan_ind = np.isnan(x_num[:, self.nan_cols]).astype(np.float32) if len(self.nan_cols) > 0 else None
        x = x_num.copy()
        nan_mask = np.isnan(x)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            x[rows, cols] = self.medians[cols]
        if len(self.log_cols) > 0:
            sub = x[:, self.log_cols]
            x[:, self.log_cols] = np.sign(sub) * np.log1p(np.abs(sub))
        x = np.clip((x - self.means) / self.stds, -8.0, 8.0).astype(np.float32)
        if nan_ind is not None:
            x = np.hstack([x, nan_ind]).astype(np.float32, copy=False)
        return x


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    \"\"\"Tabular ResNet-MLP dengan Entity Embeddings + Pre-Norm Residual Blocks.\"\"\"

    def __init__(self, num_in_dim: int, cat_cardinalities: list[int], hidden_dim: int = 256, dropout: float = 0.20, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card + 1, min(16, max(4, (card + 2) // 2))) for card in cat_cardinalities
        ])
        emb_total_dim = sum(e.embedding_dim for e in self.embeddings)
        in_dim = num_in_dim + emb_total_dim
        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout * 0.5)
        )
        self.res1 = ResBlock(hidden_dim, dropout)
        self.res2 = ResBlock(hidden_dim, dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, num_classes))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1) if embs else x_num
        h = self.input_layer(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def _prep_xgb_matrix(x: np.ndarray, n_num: int) -> np.ndarray:
    if x.shape[1] > n_num:
        cat_view = x[:, n_num:]
        cat_view[cat_view < 0] = np.nan
    return x


def _prep_cat_indices(raw_cat: np.ndarray, card_list: list[int]) -> np.ndarray:
    out = raw_cat.astype(np.int64, copy=True)
    for j, card in enumerate(card_list):
        col = out[:, j]
        col[(col < 0) | (col >= card)] = card
    return out


@torch.no_grad()
def _predict_nn_batches(model: TabularResNet, x_num: np.ndarray, x_cat: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    n = len(x_num)
    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        logits = model(torch.from_numpy(x_num[start:end]), torch.from_numpy(x_cat[start:end]))
        probs[start:end] = F.softmax(logits, dim=1).numpy()
    return probs


def _register_standalone_pickle_shims() -> None:
    \"\"\"Pastikan objek pickled (InFoldFeatureTransformer, InFoldNumericScaler) termuat tanpa folder task_1/src/.\"\"\"
    shims = {
        "task_1": {},
        "task_1.src": {},
        "task_1.src.features": {"InFoldFeatureTransformer": InFoldFeatureTransformer},
        "task_1.src.train_nn": {"InFoldNumericScaler": InFoldNumericScaler, "TabularResNet": TabularResNet},
    }
    for mod_name, attrs in shims.items():
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            sys.modules[mod_name] = m
        else:
            m = sys.modules[mod_name]
        for k, v in attrs.items():
            if not hasattr(m, k):
                setattr(m, k, v)


class _CrossPlatformUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module in ("pathlib", "pathlib._local") and name == "PosixPath" and os.name == "nt":
            return pathlib.WindowsPath
        if module == "task_1.src.features" and name == "InFoldFeatureTransformer":
            return InFoldFeatureTransformer
        if module == "task_1.src.train_nn" and name == "InFoldNumericScaler":
            return InFoldNumericScaler
        return super().find_class(module, name)


def compat_load_pickle(path: Path | str) -> Any:
    _register_standalone_pickle_shims()
    with open(path, "rb") as f:
        return _CrossPlatformUnpickler(f).load()


def compat_save_pickle(obj: Any, path: Path | str) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out_p


def fit_macro_f1_multipliers(probs: np.ndarray, y_true: np.ndarray, n_iters: int = 12, n_grid: int = 400) -> np.ndarray:
    \"\"\"Exact Coordinate Ascent Optimizer untuk Class Multipliers pada Macro F1.\"\"\"
    n_classes = probs.shape[1]
    support = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    priors = support / len(y_true)
    w = (1.0 / np.maximum(priors, 1e-6)) ** 0.35
    w = w / w[0]
    best_global_w = w.copy()
    best_global_f1 = compute_macro_f1(y_true, np.argmax(probs * w, axis=1))
    for _ in range(n_iters):
        improved = False
        for k in range(n_classes):
            scaled_other = probs * w[None, :]
            scaled_other[:, k] = -1.0
            other_cls = np.argmax(scaled_other, axis=1)
            other_val = scaled_other[np.arange(len(y_true)), other_cls]
            ratios = other_val / np.maximum(probs[:, k], 1e-12)
            order = np.argsort(ratios, kind="mergesort")
            sorted_ratios, sorted_y, sorted_other = ratios[order], y_true[order], other_cls[order]
            tp = np.array([np.sum((sorted_other == c) & (sorted_y == c)) for c in range(n_classes)], dtype=np.float64)
            fp = np.array([np.sum((sorted_other == c) & (sorted_y != c)) for c in range(n_classes)], dtype=np.float64)
            y_is_k = (sorted_y == k).astype(np.float64)
            y_is_other = (sorted_y == sorted_other).astype(np.float64)
            cum_tp_k, cum_fp_k = np.cumsum(y_is_k), np.cumsum(1.0 - y_is_k)
            cand_pos = np.unique(np.append(np.linspace(0, len(sorted_ratios), num=n_grid + 1, dtype=int), int(np.searchsorted(sorted_ratios, w[k], side="left"))))
            best_k_f1, best_k_w, cur_tp, cur_fp, prev_pos = -1.0, w[k], tp.copy(), fp.copy(), 0
            for pos in cand_pos:
                if pos > prev_pos:
                    so, syo = sorted_other[prev_pos:pos], y_is_other[prev_pos:pos]
                    cur_tp -= np.bincount(so, weights=syo, minlength=n_classes)
                    cur_fp -= np.bincount(so, weights=1.0 - syo, minlength=n_classes)
                    cur_tp[k], cur_fp[k] = cum_tp_k[pos - 1], cum_fp_k[pos - 1]
                    prev_pos = pos
                denom = 2.0 * cur_tp + cur_fp + (support - cur_tp)
                sc = float(np.mean(np.where(denom > 0, (2.0 * cur_tp) / denom, 0.0)))
                if sc > best_k_f1:
                    best_k_f1 = sc
                    best_k_w = max(sorted_ratios[0] * 0.5, 1e-4) if pos == 0 else ((sorted_ratios[-1] * 1.1 + 1e-4) if pos >= len(sorted_ratios) else 0.5 * (sorted_ratios[pos - 1] + sorted_ratios[pos]))
            if best_k_f1 > best_global_f1 + 1e-6:
                w[k] = best_k_w
                w = w / w[0]
                best_global_f1 = compute_macro_f1(y_true, np.argmax(probs * w, axis=1))
                best_global_w = w.copy()
                improved = True
        if not improved:
            break
    return best_global_w


def train_full_pipeline() -> None:
    \"\"\"Melatih seluruh 5 model (4 famili × 5 fold = 25 model) + Ensemble + Post-Processing dari nol.\"\"\"
    seed_everything(SEED)
    drop_cols = set(DECOY_AND_NOISE_COLS) | set(HIGH_VAR_NOMINAL_CATS)
    select_base_cols = [c for c in (base_num_cols + base_cat_cols) if c not in drop_cols]
    tr_e0, _, _ = build_or_load_fold_entity_features(0, folds, y_true, tr_pq, te_pq, use_cache=True)
    entity_cols = tr_e0.columns
    del tr_e0
    gc.collect()
    num_cols = [c for c in base_num_cols if c not in drop_cols] + entity_cols
    cat_cols = [c for c in base_cat_cols if c not in drop_cols]
    n_num = len(num_cols)
    cat_indices = list(range(n_num, n_num + len(cat_cols)))
    feature_names = num_cols + cat_cols
    feature_types = ["q"] * n_num + ["c"] * len(cat_cols)
    fold_lf = pl.DataFrame({"_fold": folds}).lazy()

    def _load_fold_df(fold_idx: int, is_val: bool, ent_df: pl.DataFrame) -> pl.DataFrame:
        cond = (pl.col("_fold") == fold_idx) if is_val else (pl.col("_fold") != fold_idx)
        df = pl.concat([pl.scan_parquet(tr_pq).select(select_base_cols), fold_lf], how="horizontal").filter(cond).drop("_fold").collect()
        return pl.concat([df, ent_df], how="horizontal")

    oofs_dict: dict[str, np.ndarray] = {}

    # 1 & 2: LightGBM Leaf-wise & LightGBM Regularized ExtraTrees
    lgb_configs = [
        ("lgb_v05_entity_v2", {"learning_rate": 0.08, "num_leaves": 63, "min_child_samples": 50, "feature_fraction": 0.75, "lambda_l1": 0.0, "lambda_l2": 0.0, "extra_trees": False}),
        ("lgb_v09_lgb_et",    {"learning_rate": 0.08, "num_leaves": 95, "min_child_samples": 120, "feature_fraction": 0.50, "lambda_l1": 1.0, "lambda_l2": 10.0, "extra_trees": True}),
    ]
    for m_name, hp in lgb_configs:
        oof_m = np.zeros((len(y_true), NUM_CLASSES), dtype=np.float32)
        f_mods, f_tfs = [], []
        for f_idx in range(N_FOLDS):
            tr_ent, va_ent, _ = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
            tf = InFoldFeatureTransformer(num_cols, cat_cols)
            x_tr = tf.fit_transform(_load_fold_df(f_idx, False, tr_ent))
            x_va = tf.transform(_load_fold_df(f_idx, True, va_ent))
            del tr_ent, va_ent
            params = {
                "objective": "multiclass", "num_class": NUM_CLASSES, "metric": "multi_logloss",
                "boosting_type": "gbdt", "subsample": 0.8, "subsample_freq": 1, "max_bin": 255,
                "bin_construct_sample_cnt": 100000, "n_jobs": 8, "seed": SEED + f_idx, "verbose": -1, **hp,
            }
            dtr = lgb.Dataset(x_tr, label=y_true[folds != f_idx], feature_name=feature_names, categorical_feature=cat_indices, params=params, free_raw_data=True).construct()
            dva = lgb.Dataset(x_va, label=y_true[folds == f_idx], reference=dtr, categorical_feature=cat_indices, params=params, free_raw_data=True).construct()
            del x_tr
            booster = lgb.train(params, dtr, num_boost_round=1200, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
            oof_m[folds == f_idx] = booster.predict(x_va, num_iteration=booster.best_iteration).astype(np.float32)
            f_mods.append(booster)
            f_tfs.append(tf)
            del dtr, dva, x_va
            gc.collect()
        compat_save_pickle({"models": f_mods, "transformers": f_tfs, "feature_names": feature_names, "cat_cols": cat_cols, "num_cols": num_cols, "drop_cols": sorted(drop_cols), "add_entity_te": True, "fold_indices": list(range(N_FOLDS)), "id2label": ID2LABEL, "seed": SEED}, MODELS_DIR / f"{m_name}.pkl")
        oofs_dict[m_name] = oof_m

    # 3: XGBoost Depth-wise Hist
    oof_xgb = np.zeros((len(y_true), NUM_CLASSES), dtype=np.float32)
    f_mods, f_tfs = [], []
    for f_idx in range(N_FOLDS):
        tr_ent, va_ent, _ = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
        tf = InFoldFeatureTransformer(num_cols, cat_cols)
        x_tr = _prep_xgb_matrix(tf.fit_transform(_load_fold_df(f_idx, False, tr_ent)), n_num)
        x_va = _prep_xgb_matrix(tf.transform(_load_fold_df(f_idx, True, va_ent)), n_num)
        del tr_ent, va_ent
        dtr = xgb.QuantileDMatrix(x_tr, label=y_true[folds != f_idx], max_bin=128, feature_types=feature_types, enable_categorical=True, nthread=8)
        dva = xgb.QuantileDMatrix(x_va, label=y_true[folds == f_idx], ref=dtr, max_bin=128, feature_types=feature_types, enable_categorical=True, nthread=8)
        del x_tr, x_va
        booster = xgb.train({"objective": "multi:softprob", "num_class": NUM_CLASSES, "eval_metric": "mlogloss", "tree_method": "hist", "max_depth": 6, "max_bin": 128, "learning_rate": 0.10, "subsample": 0.80, "colsample_bytree": 0.45, "min_child_weight": 50.0, "reg_alpha": 1.0, "reg_lambda": 5.0, "nthread": 8, "seed": SEED + f_idx}, dtr, num_boost_round=1000, evals=[(dva, "valid_0")], early_stopping_rounds=35, verbose_eval=False)
        oof_xgb[folds == f_idx] = booster.predict(dva, iteration_range=(0, booster.best_iteration + 1)).astype(np.float32)
        f_mods.append(booster)
        f_tfs.append(tf)
        del dtr, dva
        gc.collect()
    compat_save_pickle({"models": f_mods, "transformers": f_tfs, "feature_names": feature_names, "cat_cols": cat_cols, "num_cols": num_cols, "drop_cols": sorted(drop_cols), "feature_types": feature_types, "fold_indices": list(range(N_FOLDS)), "id2label": ID2LABEL, "seed": SEED}, MODELS_DIR / "xgb_v06_entity.pkl")
    oofs_dict["xgb_v06_entity"] = oof_xgb

    # 4: CatBoost Oblivious Trees
    cb_dir = MODELS_DIR / "cat_v07_entity_folds"
    cb_dir.mkdir(parents=True, exist_ok=True)
    oof_cat = np.zeros((len(y_true), NUM_CLASSES), dtype=np.float32)
    f_paths, f_tfs = [], []
    for f_idx in range(N_FOLDS):
        tr_ent, va_ent, _ = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
        tf = InFoldFeatureTransformer(num_cols, cat_cols)
        tr_pool = cb.Pool(tf.fit_transform(_load_fold_df(f_idx, False, tr_ent)), label=y_true[folds != f_idx])
        va_pool = cb.Pool(tf.transform(_load_fold_df(f_idx, True, va_ent)), label=y_true[folds == f_idx])
        del tr_ent, va_ent
        cm = cb.CatBoostClassifier(loss_function="MultiClass", eval_metric="MultiClass", iterations=950, learning_rate=0.13, depth=6, l2_leaf_reg=6.0, rsm=0.45, border_count=128, early_stopping_rounds=40, thread_count=8, random_seed=SEED + f_idx, verbose=200)
        cm.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        oof_cat[folds == f_idx] = cm.predict_proba(va_pool).astype(np.float32)
        cp = cb_dir / f"fold{f_idx}.cbm"
        cm.save_model(str(cp))
        f_paths.append(cp)
        f_tfs.append(tf)
        del cm, tr_pool, va_pool
        gc.collect()
    compat_save_pickle({"model_paths": f_paths, "transformers": f_tfs, "feature_names": feature_names, "cat_cols": cat_cols, "num_cols": num_cols, "drop_cols": sorted(drop_cols), "fold_indices": list(range(N_FOLDS)), "id2label": ID2LABEL, "seed": SEED}, MODELS_DIR / "cat_v07_entity.pkl")
    oofs_dict["cat_v07_entity"] = oof_cat

    # 5: PyTorch Tabular ResNet-MLP
    oof_nn = np.zeros((len(y_true), NUM_CLASSES), dtype=np.float32)
    states, f_tfs, f_scls, cards_all, dims_all = [], [], [], [], []
    crit = nn.CrossEntropyLoss()
    for f_idx in range(N_FOLDS):
        seed_everything(SEED + f_idx)
        tr_ent, va_ent, _ = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
        tf = InFoldFeatureTransformer(num_cols, cat_cols)
        x_tr_a = tf.fit_transform(_load_fold_df(f_idx, False, tr_ent))
        x_va_a = tf.transform(_load_fold_df(f_idx, True, va_ent))
        del tr_ent, va_ent
        cards = [max((int(v) for v in tf.cat_mappings[c].values()), default=0) + 1 for c in cat_cols]
        sc = InFoldNumericScaler()
        xn_tr, xc_tr = sc.fit_transform(x_tr_a[:, :n_num]), _prep_cat_indices(x_tr_a[:, n_num:], cards)
        xn_va, xc_va = sc.transform(x_va_a[:, :n_num]), _prep_cat_indices(x_va_a[:, n_num:], cards)
        del x_tr_a, x_va_a
        yt_tr, yt_va = y_true[folds != f_idx].astype(np.int64), y_true[folds == f_idx].astype(np.int64)
        net = TabularResNet(xn_tr.shape[1], cards, hidden_dim=256, dropout=0.25)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-5)
        best_ll, best_st, best_pr, wait, rng = float("inf"), None, None, 0, np.random.default_rng(SEED + f_idx)
        for _ in range(12):
            net.train()
            perm = rng.permutation(len(xn_tr))
            for st in range(0, len(xn_tr), 4096):
                ib = perm[st:st + 4096]
                opt.zero_grad()
                loss = crit(net(torch.from_numpy(xn_tr[ib]), torch.from_numpy(xc_tr[ib])), torch.from_numpy(yt_tr[ib]))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sch.step()
            vp = _predict_nn_batches(net, xn_va, xc_va)
            vll = float(-np.mean(np.log(np.clip(vp[np.arange(len(yt_va)), yt_va], 1e-7, 1.0))))
            if vll < best_ll - 1e-5:
                best_ll, best_st, best_pr, wait = vll, {k: v.cpu().clone() for k, v in net.state_dict().items()}, vp, 0
            else:
                wait += 1
                if wait >= 4:
                    break
        oof_nn[folds == f_idx] = best_pr
        states.append(best_st)
        f_tfs.append(tf)
        f_scls.append(sc)
        cards_all.append(cards)
        dims_all.append(xn_tr.shape[1])
        del net, opt, sch, xn_tr, xc_tr, xn_va, xc_va
        gc.collect()
    torch.save({"state_dicts": states, "transformers": f_tfs, "scalers": f_scls, "cat_cards_per_fold": cards_all, "num_in_dims": dims_all, "cat_cols": cat_cols, "num_cols": num_cols, "drop_cols": sorted(drop_cols), "fold_indices": list(range(N_FOLDS)), "hidden_dim": 256, "dropout": 0.25, "id2label": ID2LABEL, "seed": SEED}, MODELS_DIR / "nn_v08_resnet.pt")
    oofs_dict["nn_v08_resnet"] = oof_nn

    # 6: Nested Log-Odds Ensemble + Power Temp Calibration (alpha=0.85) + Macro-F1 Multipliers
    m_ids = ["lgb_v05_entity_v2", "lgb_v09_lgb_et", "xgb_v06_entity", "cat_v07_entity", "nn_v08_resnet"]
    oof_list = [oofs_dict[m] for m in m_ids]
    log_ws, log_oof = [], np.zeros_like(oof_list[0], dtype=np.float32)
    for f_idx in range(N_FOLDS):
        rng = np.random.default_rng(SEED + f_idx)
        ti = np.where(folds != f_idx)[0]
        si = rng.choice(ti, size=min(250_000, len(ti)), replace=False)
        mats = [np.log(np.clip(p[si], 1e-6, 1.0)) for p in oof_list]
        yt_s = y_true[si]
        def _obj(lv: np.ndarray) -> float:
            ew = np.exp(lv - np.max(lv))
            ww = ew / np.sum(ew)
            bl = sum(wi * mt for wi, mt in zip(ww, mats))
            bl -= np.max(bl, axis=1, keepdims=True)
            eb = np.exp(bl)
            pr = eb / np.sum(eb, axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(pr[np.arange(len(yt_s)), yt_s], 1e-7, 1.0))))
        r = minimize(_obj, np.zeros(len(m_ids)), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4})
        ew = np.exp(r.x - np.max(r.x))
        w_f = ew / np.sum(ew)
        log_ws.append(w_f)
        vm = folds == f_idx
        bl_v = sum(wi * np.log(np.clip(p[vm], 1e-6, 1.0)) for wi, p in zip(w_f, oof_list))
        bl_v -= np.max(bl_v, axis=1, keepdims=True)
        eb_v = np.exp(bl_v)
        log_oof[vm] = (eb_v / np.sum(eb_v, axis=1, keepdims=True)).astype(np.float32)
    mean_wl = np.mean(log_ws, axis=0)
    p_cal = (log_oof.astype(np.float64) ** 0.85)
    p_cal /= np.sum(p_cal, axis=1, keepdims=True)
    fold_ws = [fit_macro_f1_multipliers(p_cal[folds != f], y_true[folds != f], n_iters=12, n_grid=400) for f in range(N_FOLDS)]
    w_best = np.mean(fold_ws, axis=0)
    compat_save_pickle({"tag": "log_blend_temp0.85", "model_ids": m_ids, "log_weights": mean_wl, "power_alpha": 0.85, "multipliers": w_best, "seed": SEED}, MODELS_DIR / "final_champion_A.pkl")


if RUN_TRAINING:
    with timer("Full 5-Model 4-Family Training Pipeline"):
        train_full_pipeline()
else:
    print("RUN_TRAINING = False -> Melewati training ulang; langsung menuju inferensi model tersimpan.")"""
        )
    )

    # -------------------------------------------------------------------------
    # Cell 4: Standalone Inference from Saved .pkl / .cbm / .pt Models
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Inferensi Multi-Famili Tanpa Train Ulang (`.pkl`, `.cbm`, `.pt`)\n\n"
            "Memuat konfigurasi `final_champion_A.pkl` dan menjalankan inferensi 5-fold dari ke-5 model terlatih (`25` model fold + *in-fold encoders*),\n"
            "dilanjutkan *Log-Odds Ensemble Blending*, kalibrasi pangkat ($\\alpha = 0.85$), dan *Macro F1 Class Multiplier Decoding*."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def _resolve_model_file(filename: str) -> Path:
    cand = MODELS_DIR / filename
    if cand.exists():
        return cand
    found = list(MODELS_DIR.rglob(filename))
    if found:
        return found[0]
    raise FileNotFoundError(f"Berkas model '{filename}' tidak ditemukan di {MODELS_DIR}")


def _resolve_cbm_path(m_path: Path | str, f_idx: int) -> Path:
    p = Path(str(m_path))
    for cand in [
        p,
        MODELS_DIR / p.parent.name / p.name,
        MODELS_DIR / "cat_v07_entity_folds" / f"fold{f_idx}.cbm",
        MODELS_DIR / p.name,
        MODELS_DIR / f"fold{f_idx}.cbm",
    ]:
        if cand.exists():
            return cand
    found = list(MODELS_DIR.rglob(f"fold{f_idx}.cbm"))
    if found:
        return found[0]
    raise FileNotFoundError(f"Berkas CatBoost fold{f_idx}.cbm tidak ditemukan di {MODELS_DIR}")


def predict_lgb_or_xgb(artifact_path: Path, is_xgb: bool = False) -> np.ndarray:
    bundle = compat_load_pickle(artifact_path)
    models = bundle["models"]
    transformers = bundle["transformers"]
    drop_cols = set(bundle.get("drop_cols", []))
    add_entity_te = bool(bundle.get("add_entity_te", True))
    fold_indices = bundle.get("fold_indices", list(range(len(models))))
    n_num = len(bundle["num_cols"])
    feature_types = bundle.get("feature_types")

    base_test_pl = pl.read_parquet(te_pq)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for f_idx, model, transformer in zip(fold_indices, models, transformers):
        if add_entity_te or is_xgb:
            _, _, te_ent = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
            cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
            del te_ent
        else:
            cur_te_pl = base_test_pl

        x_te = transformer.transform(cur_te_pl)
        if add_entity_te or is_xgb:
            del cur_te_pl
        if is_xgb:
            x_te = _prep_xgb_matrix(x_te, n_num)
            dte = xgb.DMatrix(x_te, feature_types=feature_types, enable_categorical=True)
            del x_te
            probs = model.predict(dte, iteration_range=(0, model.best_iteration + 1)).astype(np.float32)
            del dte
        else:
            probs = model.predict_proba(x_te).astype(np.float32) if hasattr(model, "predict_proba") else model.predict(x_te).astype(np.float32)
            del x_te
        test_probs += probs / len(models)
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def predict_cat(artifact_path: Path) -> np.ndarray:
    bundle = compat_load_pickle(artifact_path)
    model_paths = bundle["model_paths"]
    transformers = bundle["transformers"]
    drop_cols = set(bundle["drop_cols"])
    fold_indices = bundle["fold_indices"]

    base_test_pl = pl.read_parquet(te_pq)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for f_idx, m_path, transformer in zip(fold_indices, model_paths, transformers):
        _, _, te_ent = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
        cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
        del te_ent
        x_te = transformer.transform(cur_te_pl)
        del cur_te_pl
        model = cb.CatBoostClassifier()
        model.load_model(str(_resolve_cbm_path(m_path, int(f_idx))))
        probs = model.predict_proba(x_te).astype(np.float32)
        del x_te, model
        test_probs += probs / len(model_paths)
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


def predict_nn(artifact_path: Path) -> np.ndarray:
    _register_standalone_pickle_shims()
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "InFoldNumericScaler"):
        setattr(main_mod, "InFoldNumericScaler", InFoldNumericScaler)
    ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
    drop_cols = set(ckpt["drop_cols"])
    fold_indices = ckpt["fold_indices"]
    n_num_raw = len(ckpt["num_cols"])
    hidden_dim = int(ckpt["hidden_dim"])
    dropout = float(ckpt["dropout"])

    base_test_pl = pl.read_parquet(te_pq)
    if drop_cols:
        base_test_pl = base_test_pl.select([c for c in base_test_pl.columns if c not in drop_cols])

    test_probs = np.zeros((len(base_test_pl), NUM_CLASSES), dtype=np.float32)
    for idx_in_list, f_idx in enumerate(fold_indices):
        _, _, te_ent = build_or_load_fold_entity_features(f_idx, folds, y_true, tr_pq, te_pq, use_cache=True)
        cur_te_pl = pl.concat([base_test_pl, te_ent], how="horizontal")
        del te_ent
        transformer = ckpt["transformers"][idx_in_list]
        scaler = ckpt["scalers"][idx_in_list]
        cat_cards = ckpt["cat_cards_per_fold"][idx_in_list]
        num_in_dim = int(ckpt["num_in_dims"][idx_in_list])
        x_te_all = transformer.transform(cur_te_pl)
        del cur_te_pl
        x_te_num = scaler.transform(x_te_all[:, :n_num_raw])
        x_te_cat = _prep_cat_indices(x_te_all[:, n_num_raw:], cat_cards)
        del x_te_all
        model = TabularResNet(num_in_dim, cat_cards, hidden_dim=hidden_dim, dropout=dropout)
        model.load_state_dict(ckpt["state_dicts"][idx_in_list])
        test_probs += _predict_nn_batches(model, x_te_num, x_te_cat) / len(fold_indices)
        del x_te_num, x_te_cat, model
        gc.collect()

    del base_test_pl
    gc.collect()
    return test_probs


champ_cfg = compat_load_pickle(_resolve_model_file("final_champion_A.pkl"))
model_ids = champ_cfg["model_ids"]
log_weights = champ_cfg["log_weights"]
power_alpha = float(champ_cfg["power_alpha"])
multipliers = champ_cfg["multipliers"]

print("Model ensemble   :", model_ids)
print("Log-Odds weights :", dict(zip(model_ids, np.round(log_weights, 4).tolist())))
print("Power alpha      :", power_alpha)
print("Class multipliers:", np.round(multipliers, 4).tolist())

with timer("Inferensi 5-Model 4-Famili pada Test Set"):
    test_preds_dict = {
        "lgb_v05_entity_v2": predict_lgb_or_xgb(_resolve_model_file("lgb_v05_entity_v2.pkl"), is_xgb=False),
        "lgb_v09_lgb_et":    predict_lgb_or_xgb(_resolve_model_file("lgb_v09_lgb_et.pkl"), is_xgb=False),
        "xgb_v06_entity":    predict_lgb_or_xgb(_resolve_model_file("xgb_v06_entity.pkl"), is_xgb=True),
        "cat_v07_entity":    predict_cat(_resolve_model_file("cat_v07_entity.pkl")),
        "nn_v08_resnet":     predict_nn(_resolve_model_file("nn_v08_resnet.pt")),
    }

blend_log = np.zeros_like(test_preds_dict[model_ids[0]], dtype=np.float64)
for w_m, m_id in zip(log_weights, model_ids):
    blend_log += float(w_m) * np.log(np.clip(test_preds_dict[m_id], 1e-6, 1.0))
blend_log -= np.max(blend_log, axis=1, keepdims=True)
exp_b = np.exp(blend_log)
ens_probs = (exp_b / np.sum(exp_b, axis=1, keepdims=True)).astype(np.float32)

p_cal = ens_probs.astype(np.float64) ** power_alpha
p_cal /= np.sum(p_cal, axis=1, keepdims=True)
pred_ids = np.argmax(p_cal * multipliers[None, :], axis=1)
pred_labels = [ID2LABEL[int(i)] for i in pred_ids]
print(f"Inferensi ensemble selesai untuk {len(pred_labels):,d} baris test.")"""
        )
    )

    # -------------------------------------------------------------------------
    # Cell 5: Submission Export & Sanity Check
    # -------------------------------------------------------------------------
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Ekspor `submission.csv` & Sanity Check Wajib\n\n"
            "Memverifikasi jumlah baris (`362,245`), nama kolom, kesesuaian urutan `shipment_id` terhadap `sample_submission.csv`, nol `NaN`, serta validitas 7 kelas target."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """test_ids = pl.read_csv(TEST_DIR / "shipments.csv", columns=[ID_COL])[ID_COL].to_list()
sample_sub = pd.read_csv(SAMPLE_SUB_PATH)

sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: pred_labels})
if not (sub_df[ID_COL].values == sample_sub[ID_COL].values).all():
    sub_df = sample_sub[[ID_COL]].merge(sub_df, on=ID_COL, how="left")

validate_submission(sub_df, sample_sub, valid_labels=TARGET_CLASSES)

sub_df.to_csv(SUBMISSION_OUT_PATH, index=False)
print(f"[SAVED] {SUBMISSION_OUT_PATH} ({len(sub_df):,d} rows)")

print("\\nDistribusi Prediksi Test Final:")
for cls_name in TARGET_CLASSES:
    pct = (sub_df[TARGET_COL] == cls_name).mean() * 100.0
    print(f"  - {cls_name:22s}: {pct:6.2f}%")

sub_df.head(10)"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.8"},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _copy_models()
    _write_requirements_and_readme()
    nb_path = OUT_DIR / NB_NAME
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[CREATED] Standalone deliverable package at {OUT_DIR}")
    print(f"  - Notebook : {nb_path}")
    print(f"  - Reqs     : {OUT_DIR / 'requirements.txt'}")
    print(f"  - README   : {OUT_DIR / 'README_PANITIA.md'}")
    print(f"  - Models   : {OUT_DIR / 'models'}")


if __name__ == "__main__":
    build_notebook()
