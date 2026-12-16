"""Configuration and constants for Task 1: Shipment Logistic Dataset."""

from pathlib import Path

# Base directories
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
TASK_DIR: Path = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR: Path = TASK_DIR / "data"
TRAIN_DIR: Path = DATA_DIR / "train"
TEST_DIR: Path = DATA_DIR / "test"
SAMPLE_SUB_PATH: Path = DATA_DIR / "sample_submission.csv"

# Artifact directories (inside task_1/artifacts/ and aliases matching spec)
ARTIFACTS_DIR: Path = TASK_DIR / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
OOF_DIR: Path = ARTIFACTS_DIR / "oof"
PREDS_DIR: Path = ARTIFACTS_DIR / "preds"

# Optional task_1 subfolder paths under artifacts if referenced as artifacts/<type>/task_1/
MODELS_TASK1_DIR: Path = ROOT_DIR / "artifacts" / "models" / "task_1"
OOF_TASK1_DIR: Path = ROOT_DIR / "artifacts" / "oof" / "task_1"
PREDS_TASK1_DIR: Path = ROOT_DIR / "artifacts" / "preds" / "task_1"

# Ensure primary artifact directories exist
for _d in (MODELS_DIR, OOF_DIR, PREDS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibility & CV configuration
SEED: int = 42
N_FOLDS: int = 5
FOLDS_PATH: Path = ARTIFACTS_DIR / "folds.parquet"

# Problem & metric configuration
PROBLEM_TYPE: str = "multiclass_classification"
ID_COL: str = "shipment_id"
TARGET_COL: str = "status_penanganan"
METRIC_NAME: str = "macro_f1"
NUM_CLASSES: int = 7

# Relational table names
TABLES: tuple[str, ...] = (
    "shipments",
    "scan_events",
    "invoices",
    "route_segments",
    "couriers",
    "customers",
    "hubs",
    "promotions",
    "service_packages",
)

# Canonical target classes (7 classes)
TARGET_CLASSES: tuple[str, ...] = (
    "normal",
    "konfirmasi_alamat",
    "tertunda_operasional",
    "gagal_antar_awal",
    "retur_pengirim",
    "rusak_perjalanan",
    "klaim_hilang",
)

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(TARGET_CLASSES)}
