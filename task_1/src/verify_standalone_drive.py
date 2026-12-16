"""Strict Isolated Judge Simulation & Reproducibility Audit for Deliverable Drive Package.

Tests `task_1/deliverable_drive/EnteYakin?_Task1_Notebook.ipynb` inside a clean isolated directory
containing ONLY the notebook, `models/`, and `data/` (ZERO `shared/`, ZERO `task_1/src/`, ZERO prebuilt cache!).
Asserts 100.000000% (0 diff rows) exact match against Kaggle Champion `sub_final_A_champion.csv` (`0.60574`),
and persists the executed cell outputs back into `task_1/deliverable_drive/EnteYakin?_Task1_Notebook.ipynb`.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import nbformat
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.metrics import validate_submission
from shared.utils import timer
from task_1.src.build_standalone_deliverable import build_notebook
from task_1.src.config import DATA_DIR, ID_COL, PREDS_DIR, SAMPLE_SUB_PATH, TARGET_CLASSES, TARGET_COL

DRIVE_DIR = ROOT_DIR / "task_1" / "deliverable_drive"
NB_NAME = "EnteYakin?_Task1_Notebook.ipynb"
CHAMPION_SUB = PREDS_DIR / "sub_final_A_champion.csv"
ISOLATED_DIR = Path("/tmp/datavidia_judge_isolated_test")


def main() -> None:
    print("=" * 85, flush=True)
    print("ISOLATED JUDGE ENVIRONMENT REPRODUCIBILITY AUDIT (ZERO task_1/src, ZERO shared, ZERO cache)", flush=True)
    print("=" * 85, flush=True)

    build_notebook()
    assert CHAMPION_SUB.exists(), f"Missing {CHAMPION_SUB}"

    if ISOLATED_DIR.exists():
        shutil.rmtree(ISOLATED_DIR)
    ISOLATED_DIR.mkdir(parents=True, exist_ok=True)

    # Copy ONLY notebook + models/ (via symlinks for speed on local check, zero shared/ or task_1/src/)
    shutil.copy2(DRIVE_DIR / NB_NAME, ISOLATED_DIR / NB_NAME)
    os.symlink(DRIVE_DIR / "models", ISOLATED_DIR / "models")
    os.symlink(DATA_DIR, ISOLATED_DIR / "data")

    env_bak = os.environ.get("POLARS_MAX_THREADS")
    os.environ["POLARS_MAX_THREADS"] = "2"

    nb_iso_path = ISOLATED_DIR / NB_NAME
    with open(nb_iso_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    src_joined = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "RUN_TRAINING = False" in src_joined, "Notebook MUST have RUN_TRAINING = False by default!"

    ep = ExecutePreprocessor(timeout=2400, kernel_name="python3")
    with timer("Fresh-kernel Run All in ISOLATED judge dir (rebuilding features from raw CSV + loading models/)"):
        ep.preprocess(nb, {"metadata": {"path": str(ISOLATED_DIR)}})

    # Save executed notebook outputs directly into deliverable_drive/
    with open(DRIVE_DIR / NB_NAME, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"[SAVED EXECUTED NOTEBOOK] {DRIVE_DIR / NB_NAME}", flush=True)

    out_sub_path = ISOLATED_DIR / "submission.csv"
    assert out_sub_path.exists(), f"Notebook did not produce {out_sub_path}"

    df_nb = pd.read_csv(out_sub_path)
    df_sub = pd.read_csv(CHAMPION_SUB)
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    validate_submission(df_nb, sample_sub, valid_labels=TARGET_CLASSES)

    exact_match = float((df_nb[TARGET_COL].values == df_sub[TARGET_COL].values).mean() * 100.0)
    n_diff = int((df_nb[TARGET_COL].values != df_sub[TARGET_COL].values).sum())
    print(f"Row count           : {len(df_nb):,d}", flush=True)
    print(f"ID alignment exact  : {(df_nb[ID_COL].values == df_sub[ID_COL].values).all()}", flush=True)
    print(f"Label exact match   : {exact_match:.6f}% (diff rows = {n_diff})", flush=True)

    assert (df_nb == df_sub).all().all(), f"MISMATCH in isolated test! diff rows = {n_diff}"

    # Clean isolated temp dir
    shutil.rmtree(ISOLATED_DIR)
    if env_bak is not None:
        os.environ["POLARS_MAX_THREADS"] = env_bak

    print("\n" + "=" * 85, flush=True)
    print("ISOLATED AUDIT PASSED: 100.000000% IDENTICAL REPRODUCTION (0 DIFF ROWS, ZERO EXTERNAL MODULES)!", flush=True)
    print("=" * 85, flush=True)


if __name__ == "__main__":
    main()
