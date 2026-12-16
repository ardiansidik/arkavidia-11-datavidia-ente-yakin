"""Phase 0 Comprehensive EDA, Alignment/Shift Audit, and Pre-vs-Post Adversarial Validation."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from shared.utils import timer
from task_2.src.config import (
    EDA_FEATURES_PATH,
    ID_COL,
    IMAGE_DIR,
    SAMPLE_SUB_PATH,
    SEED,
    TARGET_COL,
)


def compute_image_stats(img_path: Path, thumb_size: int = 64) -> tuple[dict, np.ndarray]:
    """Read image metadata and compute compact visual statistics on 64x64 float32 thumbnail."""
    file_bytes = img_path.stat().st_size
    with Image.open(img_path) as im:
        fmt = im.format
        mode = im.mode
        w, h = im.size
        info_keys = sorted(str(k) for k in im.info.keys())
        exif_len = len(im.getexif())
        rgb = im.convert("RGB")
        arr_small = np.asarray(
            rgb.resize((thumb_size, thumb_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    r, g, b = arr_small[..., 0], arr_small[..., 1], arr_small[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = (max_c - min_c) / (max_c + 1e-6)

    # Vegetation / Burn / Water / Cloud proxies
    exg = 2.0 * g - r - b  # Excess Green
    redness = r - 0.5 * (g + b)
    blueness = b - 0.5 * (r + g)
    dark_frac = float((gray < 0.15).mean())
    bright_lowsat_frac = float(((gray > 0.82) & (sat < 0.18)).mean())

    # Spatial gradient (edge/texture energy)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge_energy = float(0.5 * (gx + gy))

    # Color entropy / histogram quantiles
    stats = {
        "bytes": int(file_bytes),
        "format": fmt or "UNK",
        "mode": mode,
        "width": int(w),
        "height": int(h),
        "aspect": float(w / max(h, 1)),
        "exif_len": int(exif_len),
        "info_keys": ",".join(info_keys),
        "r_mean": float(r.mean()),
        "g_mean": float(g.mean()),
        "b_mean": float(b.mean()),
        "r_std": float(r.std()),
        "g_std": float(g.std()),
        "b_std": float(b.std()),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "sat_mean": float(sat.mean()),
        "sat_std": float(sat.std()),
        "exg_mean": float(exg.mean()),
        "exg_std": float(exg.std()),
        "redness_mean": float(redness.mean()),
        "blueness_mean": float(blueness.mean()),
        "dark_frac": dark_frac,
        "bright_lowsat_frac": bright_lowsat_frac,
        "edge_energy": edge_energy,
    }
    return stats, arr_small


def best_shift_corr(gray_pre: np.ndarray, gray_post: np.ndarray, max_shift: int = 4) -> tuple[float, float, int, int]:
    """Find best Pearson correlation between pre and post grayscale over small integer shifts."""
    h, w = gray_pre.shape
    pad = max_shift
    pre_crop = gray_pre[pad : h - pad, pad : w - pad]
    pre_c = pre_crop - pre_crop.mean()
    pre_norm = float(np.sqrt((pre_c**2).sum())) + 1e-8

    zero_corr = 0.0
    best_corr = -1.0
    best_dx, best_dy = 0, 0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            sub = gray_post[pad + dy : h - pad + dy, pad + dx : w - pad + dx]
            sub_c = sub - sub.mean()
            sub_norm = float(np.sqrt((sub_c**2).sum())) + 1e-8
            corr = float((pre_c * sub_c).sum() / (pre_norm * sub_norm))
            if dx == 0 and dy == 0:
                zero_corr = corr
            if corr > best_corr:
                best_corr = corr
                best_dx, best_dy = dx, dy
    return zero_corr, best_corr, best_dx, best_dy


def run_eda() -> None:
    seed_everything(SEED)

    with timer("1. Schema & Directory Integrity Audit"):
        sub_df = pd.read_csv(SAMPLE_SUB_PATH)
        print(f"sample_submission shape: {sub_df.shape}")
        print(f"columns: {list(sub_df.columns)}")
        print(f"unique IDs: {sub_df[ID_COL].nunique()}, null count: {sub_df.isna().sum().to_dict()}")
        print(f"sample_submission value_counts:\n{sub_df[TARGET_COL].value_counts().to_dict()}")

        sub_ids = list(sub_df[ID_COL].astype(str))
        dir_ids = sorted(p.name for p in IMAGE_DIR.iterdir() if p.is_dir())
        extra_non_dirs = [p.name for p in IMAGE_DIR.iterdir() if not p.is_dir()]
        print(f"Total folders in Fenomena/: {len(dir_ids)}, non-dir files: {len(extra_non_dirs)}")
        print(f"Exact ID set match (sample_submission == Fenomena): {set(sub_ids) == set(dir_ids)}")
        print(f"Is sample_submission sorted lexicographically: {sub_ids == sorted(sub_ids)}")

        extra_files_count = 0
        missing_files = []
        for idx, img_id in enumerate(sub_ids):
            folder = IMAGE_DIR / img_id
            files = sorted(p.name for p in folder.iterdir())
            if files != ["post.jpg", "pre.jpg"]:
                extra_files_count += 1
                if extra_files_count <= 5:
                    print(f"  Unexpected files in {img_id}: {files}")
            if not (folder / "pre.jpg").exists() or not (folder / "post.jpg").exists():
                missing_files.append(img_id)
        print(f"Folders with unexpected file lists: {extra_files_count}, missing pre/post: {len(missing_files)}")

    with timer("2. Full Image Scan (6,360 images -> stats + 64x64 thumbnails + pair deltas)"):
        records = []
        pre_embs = np.zeros((len(sub_ids), 16 * 16 * 3), dtype=np.float32)
        post_embs = np.zeros((len(sub_ids), 16 * 16 * 3), dtype=np.float32)
        corrupted = []

        for i, img_id in enumerate(sub_ids):
            folder = IMAGE_DIR / img_id
            try:
                pre_stats, pre_arr = compute_image_stats(folder / "pre.jpg", thumb_size=64)
                post_stats, post_arr = compute_image_stats(folder / "post.jpg", thumb_size=64)
            except Exception as exc:
                corrupted.append((img_id, str(exc)))
                continue

            # 16x16 mean-pooled normalized vector for near-duplicate / same-event detection
            pre_16 = pre_arr.reshape(16, 4, 16, 4, 3).mean(axis=(1, 3)).reshape(-1)
            post_16 = post_arr.reshape(16, 4, 16, 4, 3).reshape(16, 4, 16, 4, 3).mean(axis=(1, 3)).reshape(-1)
            pre_16 = pre_16 / (np.linalg.norm(pre_16) + 1e-8)
            post_16 = post_16 / (np.linalg.norm(post_16) + 1e-8)
            pre_embs[i] = pre_16
            post_embs[i] = post_16

            # Pairwise differences
            diff = post_arr - pre_arr
            abs_diff = np.abs(diff)
            l1_diff = float(abs_diff.mean())
            l2_diff = float(np.sqrt((diff**2).mean()))
            pixel_change_mag = abs_diff.mean(axis=2)  # (64, 64)

            # Spatial concentration: center 32x32 vs outer ring
            center_mask = np.zeros((64, 64), dtype=bool)
            center_mask[16:48, 16:48] = True
            center_change = float(pixel_change_mag[center_mask].mean())
            border_change = float(pixel_change_mag[~center_mask].mean())
            center_border_ratio = float(center_change / (border_change + 1e-6))

            # Concentration / sparsity of change
            p90_change = float(np.percentile(pixel_change_mag, 90))
            p50_change = float(np.percentile(pixel_change_mag, 50))
            change_concentration = float(p90_change / (pixel_change_mag.mean() + 1e-6))
            high_change_frac = float((pixel_change_mag > 0.15).mean())

            # Alignment / correlation check
            gray_pre = 0.299 * pre_arr[..., 0] + 0.587 * pre_arr[..., 1] + 0.114 * pre_arr[..., 2]
            gray_post = 0.299 * post_arr[..., 0] + 0.587 * post_arr[..., 1] + 0.114 * post_arr[..., 2]
            zero_corr, best_corr, best_dx, best_dy = best_shift_corr(gray_pre, gray_post, max_shift=4)

            row = {
                "Id": img_id,
                "idx": i,
                "same_dims": (pre_stats["width"] == post_stats["width"]) and (pre_stats["height"] == post_stats["height"]),
                "l1_diff": l1_diff,
                "l2_diff": l2_diff,
                "center_change": center_change,
                "border_change": border_change,
                "center_border_ratio": center_border_ratio,
                "p90_change": p90_change,
                "p50_change": p50_change,
                "change_concentration": change_concentration,
                "high_change_frac": high_change_frac,
                "zero_shift_corr": zero_corr,
                "best_shift_corr": best_corr,
                "shift_gain": best_corr - zero_corr,
                "best_dx": best_dx,
                "best_dy": best_dy,
            }
            for k, v in pre_stats.items():
                row[f"pre_{k}"] = v
            for k, v in post_stats.items():
                row[f"post_{k}"] = v

            # Deltas
            row["d_gray_mean"] = post_stats["gray_mean"] - pre_stats["gray_mean"]
            row["d_exg_mean"] = post_stats["exg_mean"] - pre_stats["exg_mean"]
            row["d_redness_mean"] = post_stats["redness_mean"] - pre_stats["redness_mean"]
            row["d_blueness_mean"] = post_stats["blueness_mean"] - pre_stats["blueness_mean"]
            row["d_sat_mean"] = post_stats["sat_mean"] - pre_stats["sat_mean"]
            row["d_dark_frac"] = post_stats["dark_frac"] - pre_stats["dark_frac"]
            row["d_bright_lowsat_frac"] = post_stats["bright_lowsat_frac"] - pre_stats["bright_lowsat_frac"]
            row["d_edge_energy"] = post_stats["edge_energy"] - pre_stats["edge_energy"]
            row["bytes_ratio"] = post_stats["bytes"] / max(pre_stats["bytes"], 1)
            records.append(row)

        print(f"Corrupted / unreadable pairs: {len(corrupted)}")
        if corrupted:
            print("  Sample corrupted:", corrupted[:5])

    df = pd.DataFrame(records)
    pl.from_pandas(df).write_parquet(EDA_FEATURES_PATH)
    print(f"Saved EDA pair stats to {EDA_FEATURES_PATH} ({df.shape})")

    with timer("3. Metadata, Resolution, Alignment & Physical Delta Summary"):
        print(f"Formats pre: {df['pre_format'].value_counts().to_dict()} | post: {df['post_format'].value_counts().to_dict()}")
        print(f"Modes pre: {df['pre_mode'].value_counts().to_dict()} | post: {df['post_mode'].value_counts().to_dict()}")
        print(f"EXIF > 0 pre: {(df['pre_exif_len'] > 0).sum()} | post: {(df['post_exif_len'] > 0).sum()}")
        print(f"Info keys pre: {df['pre_info_keys'].value_counts().head(5).to_dict()}")
        print(f"Info keys post: {df['post_info_keys'].value_counts().head(5).to_dict()}")
        print(f"Same pre/post dimensions: {df['same_dims'].mean():.4%} ({df['same_dims'].sum()}/{len(df)})")

        pre_res = df.apply(lambda r: f"{r['pre_width']}x{r['pre_height']}", axis=1)
        post_res = df.apply(lambda r: f"{r['post_width']}x{r['post_height']}", axis=1)
        print(f"Distinct pre resolutions: {pre_res.nunique()}, top 10:\n{pre_res.value_counts().head(10).to_string()}")
        print(f"Distinct post resolutions: {post_res.nunique()}, top 10:\n{post_res.value_counts().head(10).to_string()}")
        print("\nPre width/height quantiles:")
        print(df[["pre_width", "pre_height", "pre_aspect", "pre_bytes", "post_bytes"]].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())

        print("\nAlignment & Change Magnitude Quantiles:")
        cols_align = [
            "zero_shift_corr", "best_shift_corr", "shift_gain", "l1_diff", "l2_diff",
            "center_border_ratio", "change_concentration", "high_change_frac",
            "d_gray_mean", "d_exg_mean", "d_redness_mean", "d_blueness_mean",
            "d_dark_frac", "d_bright_lowsat_frac", "d_edge_energy",
        ]
        print(df[cols_align].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_string())
        shifted_n = int(((df["best_dx"] != 0) | (df["best_dy"] != 0)).sum())
        large_shift_n = int((df["shift_gain"] > 0.05).sum())
        neg_corr_n = int((df["zero_shift_corr"] < 0.2).sum())
        print(f"Pairs with non-zero best shift (dx!=0 or dy!=0): {shifted_n}/{len(df)} ({shifted_n/len(df):.2%})")
        print(f"Pairs with shift_gain > 0.05: {large_shift_n}/{len(df)} ({large_shift_n/len(df):.2%})")
        print(f"Pairs with low zero_shift_corr < 0.20: {neg_corr_n}/{len(df)} ({neg_corr_n/len(df):.2%})")

    with timer("4. Near-Duplicate / Same-Event Similarity Audit"):
        sim_mat = pre_embs @ pre_embs.T
        np.fill_diagonal(sim_mat, -1.0)
        max_sim = sim_mat.max(axis=1)
        nn_idx = sim_mat.argmax(axis=1)

        # Also check pre vs post similarity of different IDs (crossed pairs?)
        cross_sim = pre_embs @ post_embs.T
        self_sim = np.diag(cross_sim).copy()
        np.fill_diagonal(cross_sim, -1.0)
        max_cross_other = cross_sim.max(axis=1)

        print("Nearest-neighbor cosine similarity among pre.jpg (16x16 RGB):")
        print(pd.Series(max_sim).describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]).round(4).to_string())
        for thr in (0.99, 0.98, 0.97, 0.95, 0.92):
            print(f"  pre-pre NN sim >= {thr}: {int((max_sim >= thr).sum())}/{len(df)} ({(max_sim >= thr).mean():.2%})")
        print(f"Cross-ID pre-post max sim >= 0.99: {int((max_cross_other >= 0.99).sum())}")
        print(f"Self pre-post 16x16 cosine sim mean: {self_sim.mean():.4f}, min: {self_sim.min():.4f}")

        # Connected components at threshold 0.975 on pre-pre similarity to check potential multi-tile/duplicate scenes
        adj = sim_mat >= 0.975
        visited = np.zeros(len(df), dtype=bool)
        comp_sizes = []
        for start in range(len(df)):
            if not visited[start]:
                stack = [start]
                visited[start] = True
                size = 0
                while stack:
                    u = stack.pop()
                    size += 1
                    neighbors = np.where(adj[u] & ~visited)[0]
                    for v in neighbors:
                        visited[v] = True
                        stack.append(int(v))
                comp_sizes.append(size)
        size_counts = Counter(comp_sizes)
        print(f"Connected components at pre-pre cos_sim >= 0.975: {len(comp_sizes)} groups, max_size={max(comp_sizes)}, size_dist={dict(sorted(size_counts.items())[:10])}")

    with timer("5. Pre vs Post Adversarial Validation & ID-Hash Leakage Check"):
        # Build stacked dataset: 3,180 pre (label=0) + 3,180 post (label=1)
        feat_suffixes = [
            "bytes", "width", "height", "aspect", "r_mean", "g_mean", "b_mean",
            "r_std", "g_std", "b_std", "gray_mean", "gray_std", "sat_mean", "sat_std",
            "exg_mean", "exg_std", "redness_mean", "blueness_mean",
            "dark_frac", "bright_lowsat_frac", "edge_energy",
        ]
        pre_df = df[[f"pre_{c}" for c in feat_suffixes]].copy()
        pre_df.columns = feat_suffixes
        pre_df["is_post"] = 0
        pre_df["group_id"] = df["Id"].values

        post_df = df[[f"post_{c}" for c in feat_suffixes]].copy()
        post_df.columns = feat_suffixes
        post_df["is_post"] = 1
        post_df["group_id"] = df["Id"].values

        adv_df = pd.concat([pre_df, post_df], ignore_index=True)
        gkf = GroupKFold(n_splits=5)
        oof_adv = np.zeros(len(adv_df), dtype=np.float64)
        importances = np.zeros(len(feat_suffixes), dtype=np.float64)

        for fold, (tr_idx, va_idx) in enumerate(gkf.split(adv_df[feat_suffixes], adv_df["is_post"], adv_df["group_id"])):
            model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED + fold,
                n_jobs=4,
                verbose=-1,
            )
            model.fit(adv_df.iloc[tr_idx][feat_suffixes], adv_df.iloc[tr_idx]["is_post"])
            oof_adv[va_idx] = model.predict_proba(adv_df.iloc[va_idx][feat_suffixes])[:, 1]
            importances += model.feature_importances_ / 5.0

        adv_auc = float(roc_auc_score(adv_df["is_post"], oof_adv))
        print(f"Pre vs Post Adversarial Validation ROC-AUC (5-fold GroupKFold by Id): {adv_auc:.5f}")
        imp_series = pd.Series(importances, index=feat_suffixes).sort_values(ascending=False)
        print("Top 10 Pre-vs-Post Discriminating Features:")
        print(imp_series.head(10).round(2).to_string())

        # Check if Id hex value correlates with image dimensions or stats (sanity check)
        id_int = df["Id"].apply(lambda s: int(s[:8], 16) / float(0xFFFFFFFF)).values
        id_corrs = {
            "pre_width": float(np.corrcoef(id_int, df["pre_width"])[0, 1]),
            "pre_bytes": float(np.corrcoef(id_int, df["pre_bytes"])[0, 1]),
            "l1_diff": float(np.corrcoef(id_int, df["l1_diff"])[0, 1]),
            "d_gray_mean": float(np.corrcoef(id_int, df["d_gray_mean"])[0, 1]),
        }
        print(f"ID hex order correlation check (expected ~0): { {k: round(v, 4) for k, v in id_corrs.items()} }")


if __name__ == "__main__":
    run_eda()
