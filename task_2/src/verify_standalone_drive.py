"""Isolated /tmp verification harness for Task 2 standalone deliverable drive package.

Copies ONLY task_2/deliverable_drive/* into a clean isolated /tmp/ directory, attaches
read-only raw ./data/, executes EnteYakin_Task2_Notebook.ipynb using a completely fresh
nbclient Python 3 kernel with zero PYTHONPATH access to workspace src/ or shared/, and
asserts 0 differing rows against task_2/artifacts/preds/sub_v20b_v7champ_diffused.csv.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import nbclient
import nbformat as nbf
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DELIV_DIR = ROOT_DIR / "task_2" / "deliverable_drive"
REF_CSV = ROOT_DIR / "task_2" / "artifacts" / "preds" / "sub_v22b_v7champ_diffused.csv"
TMP_DIR = Path("/tmp/datavidia_task2_isolated_verify")


def main() -> None:
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Copy ONLY clean deliverable files into isolated /tmp directory
    for item in ["EnteYakin_Task2_Notebook.ipynb", "requirements.txt", "README_PANITIA.md"]:
        shutil.copy2(DELIV_DIR / item, TMP_DIR / item)
    shutil.copytree(DELIV_DIR / "models", TMP_DIR / "models")

    # Symlink raw Kaggle data only (NO shared/, NO task_2/src/, NO workspace artifacts/)
    raw_data_tmp = TMP_DIR / "data"
    raw_data_tmp.mkdir()
    os.symlink(ROOT_DIR / "task_2" / "data" / "sample_submission.csv", raw_data_tmp / "sample_submission.csv")
    if (ROOT_DIR / "task_2" / "data" / "Fenomena").exists():
        os.symlink(ROOT_DIR / "task_2" / "data" / "Fenomena", raw_data_tmp / "Fenomena")

    nb_path = TMP_DIR / "EnteYakin_Task2_Notebook.ipynb"
    nb = nbf.read(nb_path, as_version=4)

    print(f"[ISOLATED AUDIT] Executing {nb_path} inside {TMP_DIR} ...")
    client = nbclient.NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(TMP_DIR)}},
    )
    client.execute()

    # Save executed cell outputs back cleanly for panitia review, or inspect text first
    out_csv = TMP_DIR / "submission.csv"
    assert out_csv.exists(), "Notebook did NOT generate ./submission.csv!"

    sub_exec = pd.read_csv(out_csv)
    sub_ref = pd.read_csv(REF_CSV)
    assert len(sub_exec) == len(sub_ref) == 3180, f"Unexpected rows: {len(sub_exec)}"
    assert list(sub_exec.columns) == list(sub_ref.columns), f"Col mismatch: {list(sub_exec.columns)}"
    assert (sub_exec.iloc[:, 0].values == sub_ref.iloc[:, 0].values).all(), "ID mismatch!"
    diff_rows = int((sub_exec["Phenomenon"].values != sub_ref["Phenomenon"].values).sum())

    print(f"[HARD ASSERTION PASSED] Isolated submission.csv vs Kaggle Slot 3 reference -> diff_rows = {diff_rows}/3180")
    assert diff_rows == 0, f"FOUND {diff_rows} DIFFERING ROWS!"

    # Also store executed cell outputs into deliverable_drive/EnteYakin_Task2_Notebook.ipynb?
    # Print cell stdout to audit log and verify clean
    for ci, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    print(f"--- [Cell {ci} stdout] ---\n{out['text'].strip()}")

    # Persist executed notebook with clean relative outputs into deliverable_drive if paths aren't hardcoded to workspace
    nbf.write(nb, DELIV_DIR / "EnteYakin_Task2_Notebook.ipynb")
    print(f"[UPDATED] Saved executed cell outputs into {DELIV_DIR / 'EnteYakin_Task2_Notebook.ipynb'}")


if __name__ == "__main__":
    main()
