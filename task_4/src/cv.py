"""Deterministic 5-Fold StratifiedGroupKFold & Test-Matched Val-Corrupted Recipe Generator."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything

# Verified Phase 0 horizontal mirror duplicate pair in train
MIRROR_DUP_PAIR: tuple[str, str] = (
    "train_6f257d1254bcedbe8be48ed35395275e4f03576517a14ec52da2b18af1764043",
    "train_9db8837b531d2e25271e42a46b11b92d15b78734d60beeb37c615105ea111df5",
)


def _sample_val_corruption_recipe(rng: np.random.Generator) -> str:
    """Sample a deterministic test-matched corruption recipe as a JSON string."""
    # Primary corruption: 64% RGB noise, 26% blur (50/50 Gaussian vs motion), 10% none
    p_prim = float(rng.random())
    if p_prim < 0.64:
        primary = "rgb_noise"
        noise_sigma = float(rng.uniform(25.0, 58.0))
        blur_type = "none"
        blur_sigma = 0.0
        motion_ksize = 0
        motion_angle = 0.0
    elif p_prim < 0.90:
        primary = "blur"
        noise_sigma = 0.0
        if float(rng.random()) < 0.50:
            blur_type = "gaussian"
            blur_sigma = float(rng.uniform(2.0, 6.5))
            motion_ksize = 0
            motion_angle = 0.0
        else:
            blur_type = "motion"
            blur_sigma = 0.0
            motion_ksize = int(rng.choice([11, 13, 15, 17, 19, 21, 23, 25, 27]))
            motion_angle = float(rng.uniform(0.0, 180.0))
    else:
        primary = "none"
        noise_sigma = 0.0
        blur_type = "none"
        blur_sigma = 0.0
        motion_ksize = 0
        motion_angle = 0.0

    # Luma compression: 10% dark override [0.35, 0.58], else [0.65, 0.92]
    if float(rng.random()) < 0.10:
        luma_scale = float(rng.uniform(0.35, 0.58))
    else:
        luma_scale = float(rng.uniform(0.65, 0.92))
    contrast_scale = float(rng.uniform(0.85, 1.05))

    # Color mode: 42% tint, 8% invert, 3% gray, 47% none
    p_col = float(rng.random())
    if p_col < 0.42:
        color_mode = "tint"
        # Ensure strong cast matching test |tint| > 25 regime
        tint_rgb = [int(x) for x in rng.integers(-35, 36, size=3)]
        if max(abs(tint_rgb[0] - tint_rgb[1]), abs(tint_rgb[1] - tint_rgb[2])) < 26:
            ch = int(rng.integers(0, 3))
            sign = 1 if float(rng.random()) < 0.5 else -1
            tint_rgb[ch] = int(np.clip(tint_rgb[ch] + sign * 30, -35, 35))
    elif p_col < 0.50:
        color_mode = "invert"
        tint_rgb = [0, 0, 0]
    elif p_col < 0.53:
        color_mode = "gray"
        tint_rgb = [0, 0, 0]
    else:
        color_mode = "none"
        tint_rgb = [0, 0, 0]

    # Geometry mode: 20% sq1024 (crop_resize or pad_resize), 80% orig
    if float(rng.random()) < 0.20:
        geom_mode = "sq1024"
        sq_submode = "crop_resize" if float(rng.random()) < 0.5 else "pad_resize"
    else:
        geom_mode = "orig"
        sq_submode = "none"

    # D4 transform: 75% orig (0), 25% uniform over 1..7
    d4_code = 0 if float(rng.random()) < 0.75 else int(rng.integers(1, 8))

    recipe: dict[str, Any] = {
        "primary": primary,
        "noise_sigma": round(noise_sigma, 4),
        "blur_type": blur_type,
        "blur_sigma": round(blur_sigma, 4),
        "motion_ksize": motion_ksize,
        "motion_angle": round(motion_angle, 2),
        "luma_scale": round(luma_scale, 4),
        "contrast_scale": round(contrast_scale, 4),
        "color_mode": color_mode,
        "tint_rgb": tint_rgb,
        "geom_mode": geom_mode,
        "sq_submode": sq_submode,
        "d4_code": d4_code,
    }
    return json.dumps(recipe, sort_keys=True)


def build_folds() -> pd.DataFrame:
    """Build and lock 5-fold StratifiedGroupKFold assignment with deterministic Val-Corrupted recipes."""
    seed_everything(cfg.SEED)
    meta = pd.read_parquet(cfg.IMAGE_META_PATH)
    tr = meta[meta["split"] == "train"].copy()
    assert len(tr) == cfg.EXPECTED_TRAIN_IMAGES, f"Expected {cfg.EXPECTED_TRAIN_IMAGES}, got {len(tr)}"

    tr = tr.sort_values("image_id").reset_index(drop=True)

    # Group mirror duplicate pair together
    dup_set = set(MIRROR_DUP_PAIR)
    assert dup_set.issubset(set(tr["image_id"])), "Mirror duplicate pair not found in train!"
    tr["group_id"] = np.where(tr["image_id"].isin(dup_set), "dup_pair_0", tr["image_id"])

    # Composite stratification: (has_cat3, seg_tertile, is_exif6_or_high_res) with fallback
    has_cat3 = (tr["n_cat3"] > 0).astype(int)
    seg_bin = pd.qcut(tr["n_segs"], q=3, labels=[0, 1, 2]).astype(int)
    is_special = ((tr["exif_orientation"] == 6) | (tr["megapixels"] > 4.0)).astype(int)

    raw_stratum = [
        f"c3{c3}_s{sb}_sp{sp}" for c3, sb, sp in zip(has_cat3, seg_bin, is_special)
    ]
    base_stratum = [f"c3{c3}_s{sb}" for c3, sb in zip(has_cat3, seg_bin)]
    counts = pd.Series(raw_stratum).value_counts()
    tr["stratum"] = [
        r if counts[r] >= cfg.N_FOLDS else b for r, b in zip(raw_stratum, base_stratum)
    ]

    sgkf = StratifiedGroupKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    tr["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(tr, tr["stratum"], tr["group_id"])):
        tr.loc[val_idx, "fold"] = fold_idx

    # Deterministic Val-Corrupted recipe per sorted image_id
    rng = np.random.default_rng(cfg.SEED)
    tr["val_corruption_recipe"] = [_sample_val_corruption_recipe(rng) for _ in range(len(tr))]

    keep_cols = [
        "image_id",
        "path",
        "fold",
        "group_id",
        "stratum",
        "width",
        "height",
        "n_segs",
        "n_cat1",
        "n_cat2",
        "n_cat3",
        "n_cat4",
        "cat_combo",
        "exif_orientation",
        "megapixels",
        "val_corruption_recipe",
    ]
    folds_df = tr[keep_cols].copy()
    for c in ("fold", "width", "height", "n_segs", "n_cat1", "n_cat2", "n_cat3", "n_cat4", "exif_orientation"):
        folds_df[c] = folds_df[c].astype(int)

    # Hard assertions
    assert len(folds_df) == 302
    assert not folds_df.isna().any().any(), "Null values found in folds_df!"
    assert set(folds_df["fold"].unique()) == {0, 1, 2, 3, 4}
    pair_folds = folds_df[folds_df["image_id"].isin(dup_set)]["fold"].nunique()
    assert pair_folds == 1, f"Mirror pair split across {pair_folds} folds!"

    folds_df.to_parquet(cfg.FOLDS_PATH, index=False)
    return folds_df


def print_fold_diagnostics(folds_df: pd.DataFrame) -> None:
    """Print detailed per-fold balance table across classes, segment tails, and Val-Corrupted recipes."""
    print(f"Saved locked CV folds to {cfg.FOLDS_PATH} ({len(folds_df)} rows)")
    dup_fold = int(folds_df[folds_df["group_id"] == "dup_pair_0"]["fold"].iloc[0])
    print(f"Mirror duplicate pair group 'dup_pair_0' assigned to Fold {dup_fold}.")

    recipes = [json.loads(s) for s in folds_df["val_corruption_recipe"]]
    folds_df = folds_df.copy()
    folds_df["primary"] = [r["primary"] for r in recipes]
    folds_df["color_mode"] = [r["color_mode"] for r in recipes]
    folds_df["geom_mode"] = [r["geom_mode"] for r in recipes]
    folds_df["d4_rot"] = [r["d4_code"] != 0 for r in recipes]

    print("\n--- PER-FOLD BALANCE TABLE ---")
    rows = []
    for f in range(cfg.N_FOLDS):
        sub = folds_df[folds_df["fold"] == f]
        rows.append(
            {
                "fold": f,
                "n_imgs": len(sub),
                "n_segs_sum": int(sub["n_segs"].sum()),
                "n_segs_med": float(sub["n_segs"].median()),
                "has_cat3_imgs": int((sub["n_cat3"] > 0).sum()),
                "n_cat1_segs": int(sub["n_cat1"].sum()),
                "n_cat2_segs": int(sub["n_cat2"].sum()),
                "n_cat3_segs": int(sub["n_cat3"].sum()),
                "n_cat4_segs": int(sub["n_cat4"].sum()),
                "exif6_imgs": int((sub["exif_orientation"] == 6).sum()),
                "gt100_imgs": int((sub["n_segs"] > 100).sum()),
                "rcp_noise": int((sub["primary"] == "rgb_noise").sum()),
                "rcp_blur": int((sub["primary"] == "blur").sum()),
                "rcp_sq1024": int((sub["geom_mode"] == "sq1024").sum()),
                "rcp_invert": int((sub["color_mode"] == "invert").sum()),
            }
        )
    bal_df = pd.DataFrame(rows)
    print(bal_df.to_string(index=False))

    # Deviation diagnostics
    mean_segs = bal_df["n_segs_sum"].mean()
    max_seg_dev = (bal_df["n_segs_sum"] - mean_segs).abs().max() / mean_segs
    mean_c3 = bal_df["has_cat3_imgs"].mean()
    max_c3_dev = (bal_df["has_cat3_imgs"] - mean_c3).abs().max() / mean_c3
    print(f"\nMax deviation from mean -> total_segs: {100*max_seg_dev:.1f}% | has_cat3_imgs: {100*max_c3_dev:.1f}%")
    print("\nOverall Val-Corrupted recipe counts:")
    print("  primary   :", folds_df["primary"].value_counts().to_dict())
    print("  color_mode:", folds_df["color_mode"].value_counts().to_dict())
    print("  geom_mode :", folds_df["geom_mode"].value_counts().to_dict())
    print("  d4_rot    :", folds_df["d4_rot"].value_counts().to_dict())


if __name__ == "__main__":
    df = build_folds()
    print_fold_diagnostics(df)
