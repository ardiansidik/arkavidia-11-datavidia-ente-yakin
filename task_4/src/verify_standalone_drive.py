"""Isolated /tmp Standalone Deliverable Verification & Exact Submission Parity Auditor."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg

csv.field_size_limit(sys.maxsize)

FORBIDDEN_CODE_PATTERNS = (
    r"\bimport\s+shared\b",
    r"\bfrom\s+shared\b",
    r"\bimport\s+task_4\b",
    r"\bfrom\s+task_4\b",
    r"\bautogluon\b",
    r"\bpycaret\b",
    r"\bflaml\b",
    r"\bh2o\b",
    r"\btpot\b",
    r"\bopenai\b",
    r"\banthropic\b",
    r"\bexif_transpose\b",
    r"\bpickle\.dump\b",
    r"\bjoblib\.dump\b",
)


def _check_code_compliance(nb_path: Path) -> None:
    """Validate notebook JSON, ast.parse, RUN_TRAINING=False, seeding, and standalone/rule compliance."""
    nb = json.loads(nb_path.read_text())
    assert nb.get("nbformat") == 4, f"Invalid nbformat in {nb_path.name}"
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3, f"Expected >=3 code cells in {nb_path.name}"

    all_code = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")
        all_code.append(src)

        # Strip FORBIDDEN_PROMPT_TOKENS tuple definition when scanning for forbidden model strings
        scrubbed = re.sub(
            r"FORBIDDEN_PROMPT_TOKENS\s*=\s*\([^)]*\)",
            "",
            src,
            flags=re.DOTALL,
        )
        for pat in FORBIDDEN_CODE_PATTERNS:
            assert not re.search(pat, scrubbed, flags=re.IGNORECASE), (
                f"Forbidden pattern '{pat}' found in {nb_path.name} cell {idx}!"
            )
        for tok in ("clip", "sam", "oneformer", "grounding", "gemma", "llava", "qwen", "gpt", "gemini"):
            assert not re.search(rf"(?<!\.)\b{tok}\b", scrubbed, flags=re.IGNORECASE), (
                f"Forbidden prompt/VLM token '{tok}' found in {nb_path.name} cell {idx}!"
            )

    joined = "\n".join(all_code)
    assert re.search(r"^\s*RUN_TRAINING\s*=\s*False\b", joined, flags=re.MULTILINE), (
        f"RUN_TRAINING = False default flag missing in {nb_path.name}!"
    )
    assert "seed_everything" in joined, f"seed_everything missing in {nb_path.name}!"


def _check_checkpoints_isolated(tmp_dir: Path, manifest: dict[str, Any]) -> None:
    """Verify every .pt in models/ loads cleanly in an isolated subprocess with zero repo access."""
    models_dir = tmp_dir / "models"
    ckpt_files = [models_dir / str(m["filename"]) for m in manifest["models"]]
    pol = manifest.get("polarity", {})
    if pol.get("enabled", False):
        pol_dir = models_dir / str(pol.get("subdir", "polarity_resnet34"))
        pol_files = sorted(pol_dir.glob("polarity_f*.pt"))
        assert len(pol_files) == int(pol.get("n_folds", len(pol_files))) and len(pol_files) > 0, (
            f"Expected {pol.get('n_folds')} polarity checkpoints in {pol_dir}"
        )
        ckpt_files.extend(pol_files)

    ori = manifest.get("orientation", {})
    if ori.get("enabled", False):
        ori_dir = models_dir / str(ori.get("subdir", "orientation_resnet34"))
        ori_files = sorted(ori_dir.glob("orientation_f*.pt"))
        assert len(ori_files) == int(ori.get("n_folds", len(ori_files))) and len(ori_files) > 0, (
            f"Expected {ori.get('n_folds')} orientation checkpoints in {ori_dir}"
        )
        ckpt_files.extend(ori_files)

    stf = manifest.get("stuff_seg", {})
    if stf.get("enabled", False):
        stf_p = models_dir / str(stf.get("filename", "stuff_segformer.pt"))
        assert stf_p.is_file(), f"Missing packaged Stuff specialist checkpoint: {stf_p}"
        ckpt_files.append(stf_p)

    for cp in ckpt_files:
        assert cp.is_file(), f"Missing packaged checkpoint: {cp}"

    probe_code = """
import importlib.util, json, sys, torch
assert importlib.util.find_spec("shared") is None, f"shared unexpectedly importable via {sys.path}"
assert importlib.util.find_spec("task_4") is None, f"task_4 unexpectedly importable via {sys.path}"
paths = json.loads(sys.argv[1])
for p in paths:
    d = torch.load(p, map_location="cpu", weights_only=False)
    assert isinstance(d, dict), f"{p}: expected dict checkpoint"
    assert "model_state_dict" in d, f"{p}: missing model_state_dict"
    assert "optimizer_state_dict" not in d, f"{p}: optimizer_state_dict must be stripped!"
    assert "scheduler_state_dict" not in d, f"{p}: scheduler_state_dict must be stripped!"
    assert len(d["model_state_dict"]) > 0, f"{p}: empty state_dict"
print(f"Isolated checkpoint check OK: {len(paths)} weights verified.")
"""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONPATH"] = ""
    res = subprocess.run(
        [sys.executable, "-I", "-c", probe_code, json.dumps([str(p) for p in ckpt_files])],
        cwd=str(tmp_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    print(res.stdout.strip(), flush=True)


def compare_submissions_exact(ref_csv: Path, pred_csv: Path) -> None:
    """Assert 0 row, column, image_id, or parsed segment/RLE differences between reference and predicted CSVs."""
    ref_df = pd.read_csv(ref_csv)
    pred_df = pd.read_csv(pred_csv)
    assert len(ref_df) == len(pred_df), f"Row count mismatch: {len(pred_df)} != {len(ref_df)}"
    assert list(ref_df.columns) == list(pred_df.columns), (
        f"Column mismatch: {list(pred_df.columns)} != {list(ref_df.columns)}"
    )
    assert (ref_df["image_id"].values == pred_df["image_id"].values).all(), "image_id ordering mismatch!"
    assert not pred_df.isna().any().any(), "NaNs detected in predicted CSV!"

    diff_rows = 0
    for iid, r_str, p_str in zip(
        ref_df["image_id"].tolist(),
        ref_df["segments"].tolist(),
        pred_df["segments"].tolist(),
    ):
        r_segs = json.loads(r_str)
        p_segs = json.loads(p_str)
        r_set = {(int(s["category_id"]), tuple(s["segmentation"]["size"]), tuple(s["segmentation"]["counts"])) for s in r_segs}
        p_set = {(int(s["category_id"]), tuple(s["segmentation"]["size"]), tuple(s["segmentation"]["counts"])) for s in p_segs}
        if r_set != p_set:
            diff_rows += 1
    assert diff_rows == 0, f"Submission mismatch vs reference on {diff_rows}/{len(ref_df)} rows!"
    print(f"Submission exact parity PASSED: 0/{len(ref_df)} differing rows vs {ref_csv.name}", flush=True)


def verify_deliverable_dir(
    deliverable_dir: Path,
    ref_csv: Path | None = None,
    pred_csv: Path | None = None,
    smoke_check_only: bool = True,
) -> None:
    """Run full standalone audit inside an isolated /tmp directory."""
    deliverable_dir = Path(deliverable_dir).resolve()
    assert deliverable_dir.is_dir(), f"Deliverable directory not found: {deliverable_dir}"

    tmp_root = Path(tempfile.mkdtemp(prefix="task4_verify_standalone_"))
    tmp_pkg = tmp_root / "pkg"
    try:
        shutil.copytree(deliverable_dir, tmp_pkg)

        req_p = tmp_pkg / "requirements.txt"
        readme_p = tmp_pkg / "README_PANITIA.md"
        manifest_p = tmp_pkg / "models" / "inference_manifest.json"
        assert req_p.is_file() and req_p.stat().st_size > 0, "Missing requirements.txt"
        assert readme_p.is_file() and readme_p.stat().st_size > 0, "Missing README_PANITIA.md"
        assert manifest_p.is_file(), "Missing models/inference_manifest.json"

        nbs = list(tmp_pkg.glob("*.ipynb"))
        assert len(nbs) == 1, f"Expected exactly 1 .ipynb in deliverable_dir, found {len(nbs)}: {nbs}"
        nb_path = nbs[0]

        manifest = json.loads(manifest_p.read_text())
        _check_code_compliance(nb_path)
        _check_checkpoints_isolated(tmp_pkg, manifest)

        if not smoke_check_only:
            # Execute all code cells of the notebook in the isolated directory with local data linked
            data_link = tmp_pkg / "data"
            if not data_link.exists() and cfg.DATA_DIR.is_dir():
                data_link.symlink_to(cfg.DATA_DIR.resolve())
            exec_script = tmp_root / "run_nb.py"
            nb = json.loads(nb_path.read_text())
            cells_code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code")
            exec_script.write_text(cells_code)
            clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            clean_env["PYTHONPATH"] = ""
            subprocess.run(
                [sys.executable, "-I", str(exec_script)],
                cwd=str(tmp_pkg),
                env=clean_env,
                check=True,
            )
            gen_csv = tmp_pkg / str(manifest.get("final_sub_name", "submission.csv"))
            assert gen_csv.is_file(), f"Notebook execution did not produce {gen_csv}"
            if ref_csv is not None:
                compare_submissions_exact(ref_csv, gen_csv)
        elif ref_csv is not None and pred_csv is not None:
            compare_submissions_exact(ref_csv, pred_csv)

        print(f"STANDALONE DELIVERABLE VERIFICATION PASSED: {deliverable_dir}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Standalone Task 4 Deliverable in Isolated /tmp")
    parser.add_argument("--deliverable-dir", type=str, default=str(cfg.DELIVERABLE_DIR))
    parser.add_argument("--ref-csv", type=str, default="")
    parser.add_argument("--pred-csv", type=str, default="")
    parser.add_argument("--smoke-check-only", action="store_true")
    args = parser.parse_args()

    ref_p = Path(args.ref_csv) if args.ref_csv else None
    pred_p = Path(args.pred_csv) if args.pred_csv else None
    verify_deliverable_dir(
        deliverable_dir=Path(args.deliverable_dir),
        ref_csv=ref_p,
        pred_csv=pred_p,
        smoke_check_only=args.smoke_check_only,
    )


if __name__ == "__main__":
    main()
