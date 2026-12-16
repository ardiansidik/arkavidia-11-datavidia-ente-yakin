"""Configuration and locked constants for Task 4: Blind Segmentation."""

from pathlib import Path

# Base directories
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
TASK_DIR: Path = Path(__file__).resolve().parents[1]

# Data & specification paths (READ-ONLY)
DATA_DIR: Path = TASK_DIR / "data"
TRAIN_DIR: Path = DATA_DIR / "train"
TRAIN_IMAGES_DIR: Path = TRAIN_DIR / "images"
TRAIN_ANN_PATH: Path = TRAIN_DIR / "annotation.csv"
TEST_DIR: Path = DATA_DIR / "test"
TEST_IMAGES_DIR: Path = TEST_DIR / "images"
SAMPLE_SUB_PATH: Path = DATA_DIR / "sample_submission.csv"
SPEC_PATH: Path = TASK_DIR / "Task-4 Datavidia 11.0.md"

# Artifact directories
ARTIFACTS_DIR: Path = TASK_DIR / "artifacts"
AUDIT_DIR: Path = ARTIFACTS_DIR / "audit"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
OOF_DIR: Path = ARTIFACTS_DIR / "oof"
PREDS_DIR: Path = ARTIFACTS_DIR / "preds"
DELIVERABLE_DIR: Path = TASK_DIR / "deliverable_drive"

# Ensure primary directories exist
for _d in (DATA_DIR, TASK_DIR / "src", AUDIT_DIR, MODELS_DIR, OOF_DIR, PREDS_DIR, DELIVERABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Key artifact paths
FOLDS_PATH: Path = ARTIFACTS_DIR / "folds.parquet"
IMAGE_META_PATH: Path = AUDIT_DIR / "image_metadata.parquet"
EDA_SUMMARY_PATH: Path = AUDIT_DIR / "eda_summary.json"
EXPERIMENT_LOG_PATH: Path = TASK_DIR / "EXPERIMENT_LOG.md"

# Reproducibility & CV configuration
SEED: int = 42
N_FOLDS: int = 5
DAILY_SUB_LIMIT: int = 2
MAX_FINAL_SUBS: int = 1

# Problem & metric configuration
PROBLEM_TYPE: str = "panoptic_segmentation"
METRIC_NAME: str = "panoptic_quality"
ID_COL: str = "image_id"
TARGET_COL: str = "segments"
EXPECTED_TRAIN_IMAGES: int = 302
EXPECTED_TEST_IMAGES: int = 401
IOU_MATCH_THRESHOLD: float = 0.5

# Anonymous class definitions from official spec
CLASS_NAMES: dict[int, str] = {
    1: "Alfa",
    2: "Beta",
    3: "Gama",
    4: "Delta",
}
STUFF_CLASSES: tuple[int, ...] = (1,)
THING_CLASSES: tuple[int, ...] = (2, 3, 4)
ALL_CLASSES: tuple[int, ...] = (1, 2, 3, 4)
