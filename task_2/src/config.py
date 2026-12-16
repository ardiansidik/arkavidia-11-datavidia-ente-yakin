"""Configuration and constants for Task 2: World Phenomena (Image Pairs)."""

from pathlib import Path

# Base directories
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
TASK_DIR: Path = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR: Path = TASK_DIR / "data"
IMAGE_DIR: Path = DATA_DIR / "Fenomena"
SAMPLE_SUB_PATH: Path = DATA_DIR / "sample_submission.csv"

# Artifact directories
ARTIFACTS_DIR: Path = TASK_DIR / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
OOF_DIR: Path = ARTIFACTS_DIR / "oof"
PREDS_DIR: Path = ARTIFACTS_DIR / "preds"
DELIVERABLE_DIR: Path = TASK_DIR / "deliverable_drive"

# Ensure primary directories exist
for _d in (MODELS_DIR, OOF_DIR, PREDS_DIR, DELIVERABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibility & CV configuration
SEED: int = 42
N_FOLDS: int = 5
FOLDS_PATH: Path = ARTIFACTS_DIR / "folds.parquet"
EDA_FEATURES_PATH: Path = ARTIFACTS_DIR / "eda_pair_stats.parquet"

# Problem & metric configuration
PROBLEM_TYPE: str = "unsupervised_multiclass_image_pair_classification"
ID_COL: str = "Id"
TARGET_COL: str = "Phenomenon"
METRIC_NAME: str = "macro_f1"
NUM_CLASSES: int = 6
DAILY_SUB_LIMIT: int = 3

# Canonical target classes (exact capitalization required by Kaggle)
TARGET_CLASSES: tuple[str, ...] = (
    "Earthquake",
    "Fire",
    "Hurricane",
    "Tsunami",
    "Volcano",
    "Explosion",
)

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(TARGET_CLASSES)}
