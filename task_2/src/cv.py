"""Deterministic 5-Fold StratifiedGroupKFold Split Generator for Task 2.

Locks folds into task_2/artifacts/folds.parquet using:
  - groups: connected components of near-duplicate pre.jpg images (centered 16x16 corr >= 0.90)
  - strata: 8-bin physical-change proxy (median splits of d_exg_mean, d_gray_mean, pre_edge_energy)
so all experiments, clustering probes, and models share 100% identical, leakage-free folds.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import pandas as pd
import polars as pl
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_2.src.config import (
    EDA_FEATURES_PATH,
    FOLDS_PATH,
    ID_COL,
    IMAGE_DIR,
    N_FOLDS,
    SAMPLE_SUB_PATH,
    SEED,
)


def compute_near_dup_groups(ids: list[str], corr_threshold: float = 0.90) -> np.ndarray:
    """Assign connected-component group IDs for near-duplicate pre.jpg images."""
    n = len(ids)
    pre_cen = np.zeros((n, 16 * 16 * 3), dtype=np.float32)
    for i, img_id in enumerate(ids):
        with Image.open(IMAGE_DIR / img_id / "pre.jpg") as im:
            arr = (
                np.asarray(im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
                / 255.0
            ).reshape(-1)
        arr = arr - arr.mean()
        pre_cen[i] = arr / (np.linalg.norm(arr) + 1e-8)

    sim = pre_cen @ pre_cen.T
    np.fill_diagonal(sim, -1.0)
    adj = sim >= corr_threshold

    groups = np.full(n, -1, dtype=np.int32)
    gid = 0
    for start in range(n):
        if groups[start] == -1:
            stack = [start]
            groups[start] = gid
            while stack:
                u = stack.pop()
                for v in np.where(adj[u] & (groups == -1))[0]:
                    groups[v] = gid
                    stack.append(int(v))
            gid += 1
    return groups


def generate_and_verify_folds(force: bool = False) -> pl.DataFrame:
    """Generate and persist locked 5-fold StratifiedGroupKFold split."""
    seed_everything(SEED)

    if FOLDS_PATH.exists() and not force:
        print(f"[CV] Loading existing locked folds from {FOLDS_PATH}")
        return pl.read_parquet(FOLDS_PATH)

    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    eda_df = pl.read_parquet(EDA_FEATURES_PATH).to_pandas()
    assert (eda_df[ID_COL].values == sample_sub[ID_COL].values).all(), "EDA IDs out of sync with sample_submission!"

    ids = eda_df[ID_COL].tolist()
    print(f"[CV] Computing near-duplicate groups across {len(ids)} pairs...")
    groups = compute_near_dup_groups(ids, corr_threshold=0.90)
    n_groups = int(groups.max()) + 1
    print(f"[CV] Found {n_groups} groups (from {len(ids)} pairs).")

    # Physical-change stratification proxy (unsupervised, strictly label-free)
    b_exg = (eda_df["d_exg_mean"] >= eda_df["d_exg_mean"].median()).astype(int)
    b_gray = (eda_df["d_gray_mean"] >= eda_df["d_gray_mean"].median()).astype(int)
    b_edge = (eda_df["pre_edge_energy"] >= eda_df["pre_edge_energy"].median()).astype(int)
    strata = (b_exg * 4 + b_gray * 2 + b_edge).to_numpy(dtype=np.int32)

    folds = np.full(len(ids), -1, dtype=np.int8)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(ids)), strata, groups)):
        folds[val_idx] = fold_idx

    assert (folds >= 0).all() and (folds < N_FOLDS).all(), "Invalid fold assignment!"

    folds_df = pl.DataFrame(
        {
            ID_COL: ids,
            "group_id": groups,
            "strata": strata,
            "fold": folds,
        }
    )
    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    folds_df.write_parquet(FOLDS_PATH)
    print(f"[CV] Saved locked folds to {FOLDS_PATH} ({len(folds_df):,d} rows)")

    # Verification audit
    print("\n[CV AUDIT] Fold sizes, zero group leakage, and physical feature balance:")
    eda_df["fold"] = folds
    eda_df["group_id"] = groups
    for fold_idx in range(N_FOLDS):
        tr = eda_df[eda_df["fold"] != fold_idx]
        va = eda_df[eda_df["fold"] == fold_idx]
        overlap = len(set(tr["group_id"]) & set(va["group_id"]))
        assert overlap == 0, f"Group leakage detected in fold {fold_idx}: {overlap}"
        print(
            f"  - Fold {fold_idx}: n={len(va):4d} | group_overlap={overlap} | "
            f"mean(d_exg)={va['d_exg_mean'].mean():+.4f}, "
            f"mean(d_gray)={va['d_gray_mean'].mean():+.4f}, "
            f"mean(pre_edge)={va['pre_edge_energy'].mean():.4f}"
        )
    return folds_df


if __name__ == "__main__":
    generate_and_verify_folds(force=True)
