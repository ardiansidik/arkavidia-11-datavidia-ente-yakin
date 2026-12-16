"""Strict isolated standalone verification for task_3/deliverable_drive package."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DELIVERABLE_DIR = ROOT_DIR / "task_3/deliverable_drive"
NOTEBOOK_NAME = "EnteYakin?_Task3_Notebook.ipynb"
DATA_DIR = ROOT_DIR / "task_3/data"
REF_SUB_PATH = ROOT_DIR / "task_3/artifacts/preds/sub_v09_pure_encoder_5model_w15.csv"

FORBIDDEN_STRINGS = [
    "shared.",
    "task_3.src",
    "is_causal=True",
    "prefix_lm",
    "model_rope",
    "AutoGluon",
    "PyCaret",
    "FLAML",
    "ttt_",
]


def main() -> None:
    nb_src = DELIVERABLE_DIR / NOTEBOOK_NAME
    assert nb_src.exists(), f"Deliverable notebook missing: {nb_src}"
    assert (DELIVERABLE_DIR / "requirements.txt").exists(), "requirements.txt missing"
    assert (DELIVERABLE_DIR / "README_PANITIA.md").exists(), "README_PANITIA.md missing"
    assert REF_SUB_PATH.exists(), f"Reference submission missing: {REF_SUB_PATH}"

    expected_models = [
        "e1_trans_v1_base_f0.pt",
        "e2_conf_v1_base_f0.pt",
        "e3_conf_v2_small_f0.pt",
        "e4_conf_v3_small_f0.pt",
        "e5_conf_v3_small_f1.pt",
    ]
    for fn in expected_models:
        mp = DELIVERABLE_DIR / "models" / fn
        assert mp.exists(), f"Missing model checkpoint: {mp}"

    # 1. Schema + AST + Static Compliance Audit
    nb = nbformat.read(nb_src, as_version=4)
    nbformat.validate(nb)
    full_text_parts: list[str] = []
    code_sources: list[str] = []
    for idx, cell in enumerate(nb.cells):
        full_text_parts.append(cell.source)
        if cell.cell_type == "code":
            ast.parse(cell.source)
            code_sources.append(cell.source)

    full_text = "\n".join(full_text_parts)
    for bad in FORBIDDEN_STRINGS:
        assert bad not in full_text, f"Forbidden string {bad!r} found in {NOTEBOOK_NAME}!"

    joined_code = "\n\n".join(code_sources)
    assert "RUN_TRAINING = False" in joined_code, "RUN_TRAINING = False must be the default in code!"
    print(f"[PASS] 1. Schema, AST ({len(code_sources)} code cells), & static compliance OK")

    # 2. Isolated /tmp/ Staging & Fresh Subprocess Execution (no shared/, no task_3/src)
    tmp_root = Path(tempfile.mkdtemp(prefix="verify_task3_standalone_"))
    try:
        iso_dir = tmp_root / "deliverable_drive"
        iso_dir.mkdir(parents=True, exist_ok=True)
        for fn in (NOTEBOOK_NAME, "requirements.txt", "README_PANITIA.md"):
            shutil.copy2(DELIVERABLE_DIR / fn, iso_dir / fn)
        os.symlink((DELIVERABLE_DIR / "models").resolve(), iso_dir / "models")
        iso_data = iso_dir / "data"
        iso_data.mkdir(parents=True, exist_ok=True)
        for fn in ("train.csv", "test.csv", "sample_submission.csv"):
            os.symlink((DATA_DIR / fn).resolve(), iso_data / fn)

        runner_script = iso_dir / "_exec_all_cells.py"
        nb_runner_code = (
            "import nbformat\n"
            f"nb = nbformat.read({NOTEBOOK_NAME!r}, as_version=4)\n"
            "ns = {'__name__': '__main__'}\n"
            "for i, cell in enumerate(nb.cells):\n"
            "    if cell.cell_type == 'code':\n"
            "        print(f'--- Running Cell {i} ---', flush=True)\n"
            "        exec(compile(cell.source, f'cell_{i}', 'exec'), ns)\n"
        )
        runner_script.write_text(nb_runner_code, encoding="utf-8")

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        env["POLARS_MAX_THREADS"] = "2"
        env["EVAL_TASK_IDS"] = "T10081,TR00021"
        env["OUT_SUB_PATH"] = "submission.csv"

        proc = subprocess.Popen(
            [sys.executable, str(runner_script)],
            cwd=str(iso_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        assert rc == 0, f"Isolated notebook execution failed (rc={rc})"
        print("[PASS] 2. Isolated /tmp/ fresh-kernel execution (T10081 + TR00021, all 5 models) OK")

        gen_csv = iso_dir / "submission.csv"
        assert gen_csv.exists(), "Isolated execution did not produce submission.csv!"
        gen_df = pd.read_csv(gen_csv)
        ref_df = pd.read_csv(REF_SUB_PATH)
        ref_sub = ref_df[ref_df["row_id"].isin(gen_df["row_id"])].reset_index(drop=True)
        gen_df = gen_df.reset_index(drop=True)

        assert len(gen_df) == 8, f"Expected 8 rows for T10081+TR00021, got {len(gen_df)}"
        assert (gen_df["row_id"].values == ref_sub["row_id"].values).all(), "row_id alignment mismatch!"

        diff_p1 = int((gen_df["pred_1"] != ref_sub["pred_1"]).sum())
        diff_p2 = int((gen_df["pred_2"] != ref_sub["pred_2"]).sum())
        diff_any = int(((gen_df["pred_1"] != ref_sub["pred_1"]) | (gen_df["pred_2"] != ref_sub["pred_2"])).sum())

        merged = gen_df.merge(ref_sub, on="row_id", suffixes=("_nb", "_ref"))
        print("\n=== Row-by-Row Parity vs sub_v09_pure_encoder_5model_w15.csv ===")
        print(merged.to_string(index=False))
        print(f"Parity Stats: n_rows={len(gen_df)}, diff_p1={diff_p1}, diff_p2={diff_p2}, diff_any={diff_any}")
        assert diff_any == 0, f"Prediction mismatch vs final Kaggle CSV! diff_any={diff_any}"
        print("[PASS] 3. ZERO differing rows (`diff_any=0`) verified vs sub_v09_pure_encoder_5model_w15.csv!")
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)


if __name__ == "__main__":
    main()
