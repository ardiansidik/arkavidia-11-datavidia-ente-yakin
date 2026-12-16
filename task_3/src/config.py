"""Configuration and locked constants for Task 3: Predicting the Impossible."""

from pathlib import Path

# Base directories
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
TASK_DIR: Path = Path(__file__).resolve().parents[1]

# Data & specification paths (READ-ONLY)
DATA_DIR: Path = TASK_DIR / "data"
TRAIN_PATH: Path = DATA_DIR / "train.csv"
TEST_PATH: Path = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH: Path = DATA_DIR / "sample_submission.csv"
SPEC_PATH: Path = TASK_DIR / "Task-3-Datavidia-11.0.md"

# Artifact directories
ARTIFACTS_DIR: Path = TASK_DIR / "artifacts"
AUDIT_DIR: Path = ARTIFACTS_DIR / "audit"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
OOF_DIR: Path = ARTIFACTS_DIR / "oof"
PREDS_DIR: Path = ARTIFACTS_DIR / "preds"
DELIVERABLE_DIR: Path = TASK_DIR / "deliverable_drive"

# Ensure primary directories exist
for _d in (TASK_DIR / "src", AUDIT_DIR, MODELS_DIR, OOF_DIR, PREDS_DIR, DELIVERABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Key artifact paths
FOLDS_PATH: Path = ARTIFACTS_DIR / "folds.parquet"
FINGERPRINTS_PATH: Path = AUDIT_DIR / "task_fingerprints.parquet"
EDA_SUMMARY_PATH: Path = AUDIT_DIR / "eda_summary.json"
EXPERIMENT_LOG_PATH: Path = TASK_DIR / "EXPERIMENT_LOG.md"

# Reproducibility & CV configuration
SEED: int = 42
N_FOLDS: int = 5
DAILY_SUB_LIMIT: int = 3
MAX_FINAL_SUBS: int = 3

# Problem & metric configuration
PROBLEM_TYPE: str = "few_shot_in_context_stateful_string_transduction"
METRIC_NAME: str = "accuracy_at_2"
ID_COL: str = "row_id"
TASK_COL: str = "task_id"
PRED_COLS: tuple[str, str] = ("pred_1", "pred_2")

# Domain character vocabulary & cipher structure constants
INPUT_ALPHABET: str = "abdeghiklmnoprstuwy"
OUTPUT_ALPHABET: str = "abcdefghijklmnopqrstuvwxyz"
VOWELS: str = "aeiou"

# Train / Test task structure
N_TRAIN_ROWS_PER_TASK: int = 13
TRAIN_SUPPORT_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
TRAIN_QUERY_INDICES: tuple[int, ...] = (8, 9, 10, 11, 12)
TEST_T_N_SUPPORT: int = 6
TEST_T_N_QUERY: int = 5
TEST_TR_N_QUERY: int = 3

# Exact test query mixture weights (4,250 T + 450 TR = 4,700 total)
TEST_T_QUERY_WEIGHT: float = 4250.0 / 4700.0
TEST_TR_QUERY_WEIGHT: float = 450.0 / 4700.0
