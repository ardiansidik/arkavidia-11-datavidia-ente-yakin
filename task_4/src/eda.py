"""Phase 0: Comprehensive Memory-Efficient EDA, Shift/Leakage Audit & Adversarial Validation for Task 4."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import csv
import gc
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from shared.utils import timer

csv.field_size_limit(sys.maxsize)

# Palette for panoptic overlay visualization (Cat 1..4)
CAT_COLORS: dict[int, tuple[int, int, int]] = {
    1: (230, 57, 70),    # Cat 1 (Alfa, Stuff): Red
    2: (42, 187, 155),   # Cat 2 (Beta, Thing): Green/Teal
    3: (58, 134, 255),   # Cat 3 (Gama, Thing): Blue
    4: (255, 190, 11),   # Cat 4 (Delta, Thing): Yellow/Gold
}


def decode_rle_fast(counts: list[int] | np.ndarray, h: int, w: int) -> np.ndarray:
    """Decode uncompressed column-major COCO RLE into a 2D uint8 binary mask (H, W)."""
    c = np.asarray(counts, dtype=np.int64)
    assert int(c.sum()) == h * w, f"RLE sum {int(c.sum())} != {h * w}"
    vals = np.zeros(len(c), dtype=np.uint8)
    vals[1::2] = 1
    return np.repeat(vals, c).reshape((w, h)).T


def rle_stats_1d(counts: list[int], h: int, w: int) -> dict[str, Any]:
    """Compute exact area, bounding box, and pixel centroid from 1D RLE without 2D allocation."""
    c = np.asarray(counts, dtype=np.int64)
    total_px = int(c.sum())
    assert total_px == h * w, f"RLE sum {total_px} != {h * w}"

    ends = np.cumsum(c)
    fg_starts = ends[0:-1:2]
    fg_ends = ends[1::2]
    nz = fg_ends > fg_starts
    if not np.any(nz):
        return {
            "area": 0,
            "rel_area": 0.0,
            "x1": -1,
            "y1": -1,
            "x2": -1,
            "y2": -1,
            "bbox_w": 0,
            "bbox_h": 0,
            "bbox_ar": 0.0,
            "fill_ratio": 0.0,
            "cx_rel": 0.0,
            "cy_rel": 0.0,
            "n_runs": 0,
        }

    s = fg_starts[nz]
    e = fg_ends[nz]
    lens = e - s
    area = int(lens.sum())

    c1 = s // h
    c2 = (e - 1) // h
    x1 = int(c1.min())
    x2 = int(c2.max())

    wrap = c2 > c1
    if np.any(wrap):
        y1 = 0
        y2 = h - 1
    else:
        y1 = int((s % h).min())
        y2 = int(((e - 1) % h).max())

    # Exact centroid calculation across non-wrapping and wrapping runs
    r1 = s % h
    r2 = (e - 1) % h
    x_sum = 0.0
    y_sum = 0.0

    same = ~wrap
    if np.any(same):
        ls = lens[same].astype(np.float64)
        x_sum += float(np.sum(c1[same] * ls))
        y_sum += float(np.sum(ls * (r1[same] + r2[same]) * 0.5))

    if np.any(wrap):
        for sc1, sc2, sr1, sr2 in zip(c1[wrap], c2[wrap], r1[wrap], r2[wrap]):
            cnt1 = float(h - sr1)
            x_sum += cnt1 * float(sc1)
            y_sum += cnt1 * (float(sr1) + float(h - 1)) * 0.5

            n_mid = int(sc2 - sc1 - 1)
            if n_mid > 0:
                cnt_mid = float(n_mid * h)
                x_sum += float(h) * (float(sc1 + 1 + sc2 - 1) * 0.5) * float(n_mid)
                y_sum += cnt_mid * float(h - 1) * 0.5

            cnt2 = float(sr2 + 1)
            x_sum += cnt2 * float(sc2)
            y_sum += cnt2 * (float(sr2) * 0.5)

    bbox_w = x2 - x1 + 1
    bbox_h = y2 - y1 + 1
    bbox_area = bbox_w * bbox_h

    return {
        "area": area,
        "rel_area": float(area) / float(h * w),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "bbox_ar": float(bbox_w) / float(max(1, bbox_h)),
        "fill_ratio": float(area) / float(max(1, bbox_area)),
        "cx_rel": float(x_sum / float(area)) / float(w),
        "cy_rel": float(y_sum / float(area)) / float(h),
        "n_runs": int(len(s)),
    }


def check_rle_overlap_1d(segments: list[dict[str, Any]]) -> int:
    """Return total number of overlapping foreground pixels across segments via 1D interval sweep."""
    intervals = []
    for seg in segments:
        c = np.asarray(seg["segmentation"]["counts"], dtype=np.int64)
        ends = np.cumsum(c)
        fs = ends[0:-1:2]
        fe = ends[1::2]
        nz = fe > fs
        if np.any(nz):
            intervals.append(np.stack([fs[nz], fe[nz]], axis=1))
    if not intervals:
        return 0
    all_iv = np.concatenate(intervals, axis=0)
    if len(all_iv) <= 1:
        return 0
    all_iv = all_iv[np.argsort(all_iv[:, 0], kind="mergesort")]
    max_end = np.maximum.accumulate(all_iv[:-1, 1])
    ov_lens = np.maximum(0, np.minimum(max_end, all_iv[1:, 1]) - all_iv[1:, 0])
    return int(ov_lens.sum())


def analyze_annotations() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit all train annotations and produce segment-level and image-level summaries."""
    seg_rows: list[dict[str, Any]] = []
    img_rows: list[dict[str, Any]] = []

    overlap_imgs = 0
    overlap_px_total = 0
    size_mismatch_within_img = 0
    empty_imgs = 0
    empty_mask_segs = 0
    stuff_multi_imgs = 0

    with open(cfg.TRAIN_ANN_PATH, "r") as f:
        for row in csv.DictReader(f):
            iid = row[cfg.ID_COL]
            segs = json.loads(row[cfg.TARGET_COL])
            if not segs:
                empty_imgs += 1
                img_rows.append(
                    {
                        "image_id": iid,
                        "n_segs": 0,
                        "n_cat1": 0,
                        "n_cat2": 0,
                        "n_cat3": 0,
                        "n_cat4": 0,
                        "cat_combo": "",
                        "cat1_rel_area": 0.0,
                        "cat2_rel_area": 0.0,
                        "cat3_rel_area": 0.0,
                        "cat4_rel_area": 0.0,
                        "total_fg_rel_area": 0.0,
                        "ann_h": 0,
                        "ann_w": 0,
                    }
                )
                continue

            h0, w0 = segs[0]["segmentation"]["size"]
            ov_px = check_rle_overlap_1d(segs)
            if ov_px > 0:
                overlap_imgs += 1
                overlap_px_total += ov_px

            cat_cnt = Counter()
            cat_rel = Counter()
            for idx, s in enumerate(segs):
                cid = int(s["category_id"])
                sh, sw = s["segmentation"]["size"]
                if (sh, sw) != (h0, w0):
                    size_mismatch_within_img += 1
                st = rle_stats_1d(s["segmentation"]["counts"], sh, sw)
                if st["area"] == 0:
                    empty_mask_segs += 1
                cat_cnt[cid] += 1
                cat_rel[cid] += st["rel_area"]
                seg_rows.append(
                    {
                        "image_id": iid,
                        "seg_idx": idx,
                        "category_id": cid,
                        "img_h": sh,
                        "img_w": sw,
                        **st,
                    }
                )

            if cat_cnt[1] > 1:
                stuff_multi_imgs += 1
            combo = "+".join(str(c) for c in sorted(cat_cnt.keys()))
            img_rows.append(
                {
                    "image_id": iid,
                    "n_segs": len(segs),
                    "n_cat1": int(cat_cnt[1]),
                    "n_cat2": int(cat_cnt[2]),
                    "n_cat3": int(cat_cnt[3]),
                    "n_cat4": int(cat_cnt[4]),
                    "cat_combo": combo,
                    "cat1_rel_area": float(cat_rel[1]),
                    "cat2_rel_area": float(cat_rel[2]),
                    "cat3_rel_area": float(cat_rel[3]),
                    "cat4_rel_area": float(cat_rel[4]),
                    "total_fg_rel_area": float(sum(cat_rel.values())),
                    "ann_h": int(h0),
                    "ann_w": int(w0),
                }
            )

    seg_df = pd.DataFrame(seg_rows)
    ann_img_df = pd.DataFrame(img_rows)

    # Validate 1D stats against 2D decode on 3 sample segments
    with open(cfg.TRAIN_ANN_PATH, "r") as f:
        first_row = next(csv.DictReader(f))
        first_segs = json.loads(first_row[cfg.TARGET_COL])[:3]
        for s in first_segs:
            sh, sw = s["segmentation"]["size"]
            st1 = rle_stats_1d(s["segmentation"]["counts"], sh, sw)
            m2 = decode_rle_fast(s["segmentation"]["counts"], sh, sw)
            ys, xs = np.nonzero(m2)
            assert st1["area"] == len(ys)
            assert (st1["x1"], st1["y1"], st1["x2"], st1["y2"]) == (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
            )
            assert abs(st1["cx_rel"] * sw - float(xs.mean())) < 1e-4
            assert abs(st1["cy_rel"] * sh - float(ys.mean())) < 1e-4

    # Class & tail breakdown
    class_summary: dict[str, Any] = {}
    for cid in cfg.ALL_CLASSES:
        sub = seg_df[seg_df["category_id"] == cid]
        areas = sub["area"].to_numpy()
        rel = sub["rel_area"].to_numpy()
        class_summary[str(cid)] = {
            "name": cfg.CLASS_NAMES[cid],
            "type": "Stuff" if cid in cfg.STUFF_CLASSES else "Thing",
            "n_segments": int(len(sub)),
            "n_images": int(sub["image_id"].nunique()),
            "pct_images": float(sub["image_id"].nunique() / len(ann_img_df)),
            "tiny_lt_10px": int((areas < 10).sum()),
            "tiny_lt_50px": int((areas < 50).sum()),
            "tiny_lt_100px": int((areas < 100).sum()),
            "tiny_rel_lt_1e4": int((rel < 1e-4).sum()),
            "area_px_quantiles": {
                k: float(v)
                for k, v in zip(
                    ["min", "p10", "p25", "p50", "p75", "p90", "max"],
                    np.percentile(areas, [0, 10, 25, 50, 75, 90, 100]),
                )
            },
            "rel_area_quantiles": {
                k: float(v)
                for k, v in zip(
                    ["min", "p10", "p25", "p50", "p75", "p90", "max"],
                    np.percentile(rel, [0, 10, 25, 50, 75, 90, 100]),
                )
            },
            "cy_rel_p25_p50_p75": [float(x) for x in np.percentile(sub["cy_rel"], [25, 50, 75])],
            "cx_rel_p25_p50_p75": [float(x) for x in np.percentile(sub["cx_rel"], [25, 50, 75])],
            "bbox_ar_p25_p50_p75": [float(x) for x in np.percentile(sub["bbox_ar"], [25, 50, 75])],
            "fill_ratio_p25_p50_p75": [float(x) for x in np.percentile(sub["fill_ratio"], [25, 50, 75])],
        }

    n_segs = ann_img_df["n_segs"].to_numpy()
    ann_summary = {
        "n_images": int(len(ann_img_df)),
        "n_segments_total": int(len(seg_df)),
        "empty_imgs": int(empty_imgs),
        "overlap_imgs": int(overlap_imgs),
        "overlap_px_total": int(overlap_px_total),
        "empty_mask_segs": int(empty_mask_segs),
        "stuff_multi_imgs": int(stuff_multi_imgs),
        "size_mismatch_within_img": int(size_mismatch_within_img),
        "segs_per_img_stats": {
            "min": int(n_segs.min()),
            "p10": float(np.percentile(n_segs, 10)),
            "p25": float(np.percentile(n_segs, 25)),
            "p50": float(np.percentile(n_segs, 50)),
            "mean": float(np.mean(n_segs)),
            "p75": float(np.percentile(n_segs, 75)),
            "p90": float(np.percentile(n_segs, 90)),
            "max": int(n_segs.max()),
            "gt_100": int((n_segs > 100).sum()),
            "gt_150": int((n_segs > 150).sum()),
            "gt_200": int((n_segs > 200).sum()),
        },
        "cat_combos": {k: int(v) for k, v in ann_img_df["cat_combo"].value_counts().items()},
        "fg_coverage_quantiles": {
            k: float(v)
            for k, v in zip(
                ["min", "p10", "p50", "p90", "max"],
                np.percentile(ann_img_df["total_fg_rel_area"], [0, 10, 50, 90, 100]),
            )
        },
        "per_class": class_summary,
    }
    return seg_df, ann_img_df, ann_summary


def _compute_grad_stats(luma: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Compute discrete Laplacian var, Sobel Tenengrad, Immerkaer noise, and grad anisotropy."""
    h, w = luma.shape
    if h < 5 or w < 5:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    # 4-neighbor Laplacian
    lap = 4.0 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1] - luma[1:-1, :-2] - luma[1:-1, 2:]
    lap_var = float(np.var(lap))

    # 3x3 Sobel
    gx = (
        -luma[:-2, :-2] + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2] + 2.0 * luma[1:-1, 2:]
        - luma[2:, :-2] + luma[2:, 2:]
    ) / 8.0
    gy = (
        -luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] - luma[:-2, 2:]
        + luma[2:, :-2] + 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
    ) / 8.0
    tenengrad = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    gx_mean = float(np.mean(np.abs(gx)))
    gy_mean = float(np.mean(np.abs(gy)))
    anisotropy = abs(gx_mean - gy_mean) / (gx_mean + gy_mean + 1e-6)
    ratio_xy = (gx_mean + 1e-4) / (gy_mean + 1e-4)

    # Immerkaer high-frequency noise operator: [1,-2,1; -2,4,-2; 1,-2,1]
    imm = (
        luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] + luma[:-2, 2:]
        - 2.0 * luma[1:-1, :-2] + 4.0 * luma[1:-1, 1:-1] - 2.0 * luma[1:-1, 2:]
        + luma[2:, :-2] - 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
    )
    hf_noise = float(np.mean(np.abs(imm)) * np.sqrt(np.pi / 2.0) / 6.0)
    noise_to_edge = hf_noise / (tenengrad + 1e-4)
    return lap_var, tenengrad, hf_noise, noise_to_edge, anisotropy, ratio_xy


def stream_image_forensics(
    train_paths: dict[str, Path],
    test_paths: dict[str, Path],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Stream all 703 images 1-by-1 to extract native and resized photometric/geometric forensics."""
    items: list[tuple[str, str, Path]] = []
    for iid in sorted(train_paths):
        items.append(("train", iid, train_paths[iid]))
    for iid in sorted(test_paths):
        items.append(("test", iid, test_paths[iid]))

    records: list[dict[str, Any]] = []
    thumbs_32 = np.zeros((len(items), 32, 32), dtype=np.float32)

    for idx, (split, iid, path) in enumerate(items):
        file_bytes = int(path.stat().st_size)
        ext = path.suffix.lower().lstrip(".")

        with Image.open(path) as im:
            orig_mode = im.mode
            w, h = im.size
            exif = im.getexif()
            exif_present = int(bool(exif and len(exif) > 0))
            exif_ori = int(exif.get(274, -1)) if exif else -1
            rgb_im = im if orig_mode == "RGB" else im.convert("RGB")
            arr = np.asarray(rgb_im, dtype=np.uint8)

            # 32x32 grayscale thumbnail for D4 near-duplicate detection
            gray_32 = rgb_im.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
            thumbs_32[idx] = np.asarray(gray_32, dtype=np.float32)

            # Downsampled view (max side 512)
            max_side = max(w, h)
            if max_side > 512:
                scale = 512.0 / float(max_side)
                nw = max(16, int(round(w * scale)))
                nh = max(16, int(round(h * scale)))
                rs_im = rgb_im.resize((nw, nh), Image.Resampling.BILINEAR)
                arr_rs = np.asarray(rs_im, dtype=np.uint8)
            else:
                arr_rs = arr

        # Native center crop up to 512x512
        ch = min(h, 512)
        cw = min(w, 512)
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        crop = arr[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
        luma_crop = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
        nat_lap, nat_ten, nat_hf, nat_n2e, nat_aniso, nat_rxy = _compute_grad_stats(luma_crop)

        # Chromatic noise residual on (R - G)
        rg_diff = crop[:, :, 0] - crop[:, :, 1]
        rg_imm = (
            rg_diff[:-2, :-2] - 2.0 * rg_diff[:-2, 1:-1] + rg_diff[:-2, 2:]
            - 2.0 * rg_diff[1:-1, :-2] + 4.0 * rg_diff[1:-1, 1:-1] - 2.0 * rg_diff[1:-1, 2:]
            + rg_diff[2:, :-2] - 2.0 * rg_diff[2:, 1:-1] + rg_diff[2:, 2:]
        )
        nat_rgb_noise_diff = float(np.std(rg_imm))

        # Resized photometric / occlusion / border features
        rs_f = arr_rs.astype(np.float32)
        luma_rs = 0.299 * rs_f[:, :, 0] + 0.587 * rs_f[:, :, 1] + 0.114 * rs_f[:, :, 2]
        rs_lap, rs_ten, _, _, _, _ = _compute_grad_stats(luma_rs)

        mean_r = float(rs_f[:, :, 0].mean())
        mean_g = float(rs_f[:, :, 1].mean())
        mean_b = float(rs_f[:, :, 2].mean())
        std_r = float(rs_f[:, :, 0].std())
        std_g = float(rs_f[:, :, 1].std())
        std_b = float(rs_f[:, :, 2].std())

        luma_mean = float(luma_rs.mean())
        luma_std = float(luma_rs.std())
        lp01, lp05, lp50, lp95, lp99 = np.percentile(luma_rs, [1, 5, 50, 95, 99])
        luma_dyn_range = float(lp99 - lp01)

        # 64-bin Shannon entropy
        hist, _ = np.histogram(luma_rs, bins=64, range=(0.0, 256.0))
        probs = hist.astype(np.float64) / max(1.0, float(hist.sum()))
        probs = probs[probs > 0]
        luma_entropy = float(-np.sum(probs * np.log2(probs)))

        # Colorfulness / tint
        rg_abs = np.abs(rs_f[:, :, 0] - rs_f[:, :, 1])
        gb_abs = np.abs(rs_f[:, :, 1] - rs_f[:, :, 2])
        rb_abs = np.abs(rs_f[:, :, 0] - rs_f[:, :, 2])
        rgb_chroma_mean = float(np.mean(rg_abs + gb_abs + rb_abs))

        # Extreme pixel fractions
        frac_near_black = float(np.mean(luma_rs < 10.0))
        frac_exact_black = float(np.mean(np.max(arr_rs, axis=2) == 0))
        frac_near_white = float(np.mean(luma_rs > 245.0))

        # Border & corner black fractions (rotation/letterboxing)
        rh, rw = luma_rs.shape
        mh = max(2, int(round(0.03 * rh)))
        mw = max(2, int(round(0.03 * rw)))
        border_mask = np.zeros((rh, rw), dtype=bool)
        border_mask[:mh, :] = True
        border_mask[-mh:, :] = True
        border_mask[:, :mw] = True
        border_mask[:, -mw:] = True
        border_black_frac = float(np.mean(luma_rs[border_mask] < 5.0))

        ch5 = max(2, int(round(0.05 * rh)))
        cw5 = max(2, int(round(0.05 * rw)))
        corners = np.concatenate(
            [
                luma_rs[:ch5, :cw5].ravel(),
                luma_rs[:ch5, -cw5:].ravel(),
                luma_rs[-ch5:, :cw5].ravel(),
                luma_rs[-ch5:, -cw5:].ravel(),
            ]
        )
        corner_black_frac = float(np.mean(corners < 5.0))

        # 16x16 grid block flatness & black cutouts
        n_flat = 0
        n_black_blk = 0
        total_blks = 0
        for row_blk in np.array_split(luma_rs, 16, axis=0):
            for blk in np.array_split(row_blk, 16, axis=1):
                total_blks += 1
                bstd = float(blk.std())
                if bstd < 1.0:
                    n_flat += 1
                    if float(blk.mean()) < 5.0:
                        n_black_blk += 1
        flat_block_frac = float(n_flat) / float(total_blks)
        black_block_frac = float(n_black_blk) / float(total_blks)

        records.append(
            {
                "split": split,
                "image_id": iid,
                "path": str(path),
                "ext": ext,
                "file_bytes": file_bytes,
                "width": int(w),
                "height": int(h),
                "aspect_ratio": float(w) / float(h),
                "megapixels": float(w * h) / 1e6,
                "orig_mode": orig_mode,
                "exif_present": exif_present,
                "exif_orientation": exif_ori,
                "is_square_1024": int(w == 1024 and h == 1024),
                "native_laplacian_var": nat_lap,
                "native_tenengrad": nat_ten,
                "native_hf_noise": nat_hf,
                "native_noise_to_edge": nat_n2e,
                "native_grad_anisotropy": nat_aniso,
                "native_grad_ratio_xy": nat_rxy,
                "native_rgb_noise_diff": nat_rgb_noise_diff,
                "resized_laplacian_var": rs_lap,
                "resized_tenengrad": rs_ten,
                "mean_r": mean_r,
                "mean_g": mean_g,
                "mean_b": mean_b,
                "std_r": std_r,
                "std_g": std_g,
                "std_b": std_b,
                "luma_mean": luma_mean,
                "luma_std": luma_std,
                "luma_p05": float(lp05),
                "luma_p50": float(lp50),
                "luma_p95": float(lp95),
                "luma_dyn_range": luma_dyn_range,
                "luma_entropy": luma_entropy,
                "rgb_chroma_mean": rgb_chroma_mean,
                "is_effectively_gray": int(rgb_chroma_mean < 1.5),
                "tint_rg": mean_r - mean_g,
                "tint_gb": mean_g - mean_b,
                "frac_near_black": frac_near_black,
                "frac_exact_black": frac_exact_black,
                "frac_near_white": frac_near_white,
                "border_black_frac": border_black_frac,
                "corner_black_frac": corner_black_frac,
                "flat_block_frac": flat_block_frac,
                "black_block_frac": black_block_frac,
            }
        )

        del arr, arr_rs, crop, luma_crop, rs_f, luma_rs
        if (idx + 1) % 100 == 0:
            gc.collect()
            print(f"  Streamed {idx + 1}/{len(items)} images...")

    gc.collect()
    return pd.DataFrame(records), thumbs_32


def d4_near_duplicate_audit(
    meta_df: pd.DataFrame,
    thumbs_32: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute all-pairs D4-invariant normalized cross-correlation (NCC) on 32x32 thumbnails."""
    n = len(thumbs_32)
    t_names = ["orig", "rot90", "rot180", "rot270", "flip", "flip_rot90", "flip_rot180", "flip_rot270"]

    def _norm_flat(arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(n, -1).astype(np.float32)
        flat = flat - flat.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(flat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-6)
        return flat / norms

    z_base = _norm_flat(thumbs_32)
    best_sim = np.full((n, n), -2.0, dtype=np.float32)
    best_tf = np.zeros((n, n), dtype=np.int8)

    t_idx = 0
    for flipped in (False, True):
        base = np.flip(thumbs_32, axis=2) if flipped else thumbs_32
        for k in range(4):
            aug = np.rot90(base, k=k, axes=(1, 2))
            z_t = _norm_flat(aug)
            sim = z_base @ z_t.T
            mask = sim > best_sim
            best_sim[mask] = sim[mask]
            best_tf[mask] = t_idx
            t_idx += 1

    np.fill_diagonal(best_sim, -2.0)

    splits = meta_df["split"].to_numpy()
    iids = meta_df["image_id"].to_numpy()

    # Nearest neighbor stats per pair-type
    is_tr = splits == "train"
    is_te = splits == "test"

    nn_summary = {}
    for label, r_mask, c_mask in [
        ("train_train", is_tr, is_tr),
        ("train_test", is_tr, is_te),
        ("test_test", is_te, is_te),
    ]:
        sub = best_sim[np.ix_(r_mask, c_mask)]
        nn = sub.max(axis=1)
        nn_summary[label] = {
            "p50": float(np.percentile(nn, 50)),
            "p90": float(np.percentile(nn, 90)),
            "p99": float(np.percentile(nn, 99)),
            "max": float(np.max(nn)),
            "count_ge_095": int(np.sum(nn >= 0.95)),
            "count_ge_090": int(np.sum(nn >= 0.90)),
            "count_ge_085": int(np.sum(nn >= 0.85)),
        }

    # Collect upper-triangle pairs >= 0.85 plus top-15 per pair-type
    iu, ju = np.triu_indices(n, k=1)
    pair_sims = best_sim[iu, ju]
    pair_tfs = best_tf[iu, ju]

    pair_types = np.where(
        (splits[iu] == "train") & (splits[ju] == "train"),
        "train-train",
        np.where((splits[iu] == "test") & (splits[ju] == "test"), "test-test", "train-test"),
    )

    selected_idx = set(np.where(pair_sims >= 0.85)[0].tolist())
    for pt in ("train-train", "train-test", "test-test"):
        pt_mask = np.where(pair_types == pt)[0]
        top_local = pt_mask[np.argsort(-pair_sims[pt_mask])[:15]]
        selected_idx.update(top_local.tolist())

    rows = []
    for k in sorted(selected_idx, key=lambda idx_: -float(pair_sims[idx_])):
        ii, jj = int(iu[k]), int(ju[k])
        rows.append(
            {
                "pair_type": str(pair_types[k]),
                "image_id_a": str(iids[ii]),
                "split_a": str(splits[ii]),
                "image_id_b": str(iids[jj]),
                "split_b": str(splits[jj]),
                "d4_ncc": float(pair_sims[k]),
                "best_transform": t_names[int(pair_tfs[k])],
            }
        )
    dup_df = pd.DataFrame(rows)

    pair_ge_085_counts = {
        pt: int(np.sum((pair_types == pt) & (pair_sims >= 0.85)))
        for pt in ("train-train", "train-test", "test-test")
    }
    pair_ge_090_counts = {
        pt: int(np.sum((pair_types == pt) & (pair_sims >= 0.90)))
        for pt in ("train-train", "train-test", "test-test")
    }
    dup_summary = {
        "nn_stats": nn_summary,
        "pair_counts_ge_085": pair_ge_085_counts,
        "pair_counts_ge_090": pair_ge_090_counts,
        "top_train_train": dup_df[dup_df["pair_type"] == "train-train"].head(5).to_dict(orient="records"),
        "top_train_test": dup_df[dup_df["pair_type"] == "train-test"].head(5).to_dict(orient="records"),
        "top_test_test": dup_df[dup_df["pair_type"] == "test-test"].head(5).to_dict(orient="records"),
    }
    return dup_df, dup_summary


def run_adversarial_validation(meta_df: pd.DataFrame) -> dict[str, Any]:
    """Run 3-tier 5-fold LightGBM Adversarial Validation (All / Visual+Geom / Photometric-Only)."""
    y = (meta_df["split"] == "test").astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)

    target_cols = {
        "split", "image_id", "path",
        "n_segs", "n_cat1", "n_cat2", "n_cat3", "n_cat4", "cat_combo",
        "cat1_rel_area", "cat2_rel_area", "cat3_rel_area", "cat4_rel_area",
        "total_fg_rel_area", "ann_h", "ann_w",
    }
    file_cols = {"ext", "file_bytes", "orig_mode", "exif_present", "exif_orientation"}
    geom_cols = {"width", "height", "aspect_ratio", "megapixels", "is_square_1024"}

    all_feat_cols = [c for c in meta_df.columns if c not in target_cols]
    tier_defs = {
        "TierA_All": all_feat_cols,
        "TierB_Visual_Geom": [c for c in all_feat_cols if c not in file_cols],
        "TierC_Photometric_Only": [c for c in all_feat_cols if c not in file_cols and c not in geom_cols],
    }

    results: dict[str, Any] = {}
    for tier_name, cols in tier_defs.items():
        X = meta_df[cols].copy()
        for c in X.columns:
            if X[c].dtype == object or str(X[c].dtype) == "str":
                X[c] = X[c].astype("category")

        oof = np.zeros(len(X), dtype=np.float64)
        fold_aucs: list[float] = []
        imp = np.zeros(len(cols), dtype=np.float64)

        for tr_idx, va_idx in skf.split(X, y):
            clf = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=15,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=cfg.SEED,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X.iloc[tr_idx],
                y[tr_idx],
                eval_set=[(X.iloc[va_idx], y[va_idx])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            preds = clf.predict_proba(X.iloc[va_idx])[:, 1]
            oof[va_idx] = preds
            fold_aucs.append(float(roc_auc_score(y[va_idx], preds)))
            imp += clf.booster_.feature_importance(importance_type="gain") / cfg.N_FOLDS

        oof_auc = float(roc_auc_score(y, oof))
        top_idx = np.argsort(-imp)[:15]
        top_feats = [
            {"feature": cols[i], "gain": float(imp[i])}
            for i in top_idx
            if imp[i] > 0
        ]
        results[tier_name] = {
            "n_features": len(cols),
            "oof_roc_auc": oof_auc,
            "fold_auc_mean": float(np.mean(fold_aucs)),
            "fold_auc_std": float(np.std(fold_aucs)),
            "fold_aucs": fold_aucs,
            "top_features": top_feats,
        }

    # Train vs Test quantile shift table & tail exceedance rates
    shift_cols = [
        "luma_mean", "luma_std", "luma_dyn_range", "rgb_chroma_mean",
        "native_laplacian_var", "native_tenengrad", "native_hf_noise",
        "native_noise_to_edge", "native_grad_anisotropy", "native_rgb_noise_diff",
        "frac_near_black", "frac_near_white", "border_black_frac",
        "corner_black_frac", "flat_block_frac", "black_block_frac",
        "aspect_ratio", "megapixels",
    ]
    tr_df = meta_df[meta_df["split"] == "train"]
    te_df = meta_df[meta_df["split"] == "test"]
    shift_table: dict[str, Any] = {}
    for col in shift_cols:
        tr_v = tr_df[col].to_numpy()
        te_v = te_df[col].to_numpy()
        tr_p01, tr_p05, tr_p25, tr_p50, tr_p75, tr_p95, tr_p99 = np.percentile(
            tr_v, [1, 5, 25, 50, 75, 95, 99]
        )
        te_p01, te_p05, te_p25, te_p50, te_p75, te_p95, te_p99 = np.percentile(
            te_v, [1, 5, 25, 50, 75, 95, 99]
        )
        shift_table[col] = {
            "train": {"p05": float(tr_p05), "p25": float(tr_p25), "p50": float(tr_p50), "p75": float(tr_p75), "p95": float(tr_p95)},
            "test": {"p05": float(te_p05), "p25": float(te_p25), "p50": float(te_p50), "p75": float(te_p75), "p95": float(te_p95)},
            "test_lt_train_p01_cnt": int(np.sum(te_v < tr_p01)),
            "test_lt_train_p01_pct": float(np.mean(te_v < tr_p01)),
            "test_gt_train_p99_cnt": int(np.sum(te_v > tr_p99)),
            "test_gt_train_p99_pct": float(np.mean(te_v > tr_p99)),
        }

    results["shift_quantiles"] = shift_table
    results["corruption_rates"] = {
        "test_is_square_1024": int(te_df["is_square_1024"].sum()),
        "train_is_square_1024": int(tr_df["is_square_1024"].sum()),
        "test_effectively_gray": int(te_df["is_effectively_gray"].sum()),
        "train_effectively_gray": int(tr_df["is_effectively_gray"].sum()),
        "test_corner_black_gt_03": int((te_df["corner_black_frac"] > 0.30).sum()),
        "train_corner_black_gt_03": int((tr_df["corner_black_frac"] > 0.30).sum()),
        "test_black_block_gt_002": int((te_df["black_block_frac"] > 0.02).sum()),
        "train_black_block_gt_002": int((tr_df["black_block_frac"] > 0.02).sum()),
        "test_flat_block_gt_005": int((te_df["flat_block_frac"] > 0.05).sum()),
        "train_flat_block_gt_005": int((tr_df["flat_block_frac"] > 0.05).sum()),
    }
    return results


def _letterbox_image(im: Image.Image, target_w: int, target_h: int) -> tuple[Image.Image, float, int, int]:
    """Resize preserving aspect ratio and center on a dark canvas."""
    w, h = im.size
    scale = min(target_w / w, target_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (24, 24, 28))
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas, scale, ox, oy


def _render_gt_overlay(path: Path, segments: list[dict[str, Any]], cell_w: int, cell_h: int) -> Image.Image:
    """Render an image resized with semi-transparent class colors and white instance contours."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    scale = min(cell_w / w, cell_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    base = np.asarray(rgb.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)

    cat_map = np.zeros((nh, nw), dtype=np.uint8)
    inst_map = np.zeros((nh, nw), dtype=np.int32)

    for idx, seg in enumerate(segments, start=1):
        cid = int(seg["category_id"])
        sh, sw = seg["segmentation"]["size"]
        m = decode_rle_fast(seg["segmentation"]["counts"], sh, sw)
        m_rs = np.asarray(
            Image.fromarray(m * 255).resize((nw, nh), Image.Resampling.NEAREST)
        ) > 127
        cat_map[m_rs] = cid
        inst_map[m_rs] = idx

    overlay = base.copy()
    for cid, col in CAT_COLORS.items():
        mask = cat_map == cid
        if np.any(mask):
            c_arr = np.array(col, dtype=np.float32)
            overlay[mask] = 0.55 * base[mask] + 0.45 * c_arr

    # Crisp white borders between different segments
    edge = np.zeros((nh, nw), dtype=bool)
    edge[:-1, :] |= inst_map[:-1, :] != inst_map[1:, :]
    edge[:, :-1] |= inst_map[:, :-1] != inst_map[:, 1:]
    edge &= inst_map > 0
    overlay[edge] = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    canvas = Image.new("RGB", (cell_w, cell_h), (24, 24, 28))
    ox = (cell_w - nw) // 2
    oy = (cell_h - nh) // 2
    canvas.paste(Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)), (ox, oy))
    return canvas


def build_visual_audits(meta_df: pd.DataFrame, dup_df: pd.DataFrame) -> None:
    """Generate pure-PIL visual audit grids for EXIF-6, Train GT overlays, and Test corruptions."""
    font = ImageFont.load_default()
    ann_lookup: dict[str, list[dict[str, Any]]] = {}
    with open(cfg.TRAIN_ANN_PATH, "r") as f:
        for row in csv.DictReader(f):
            ann_lookup[row[cfg.ID_COL]] = json.loads(row[cfg.TARGET_COL])

    # 1. EXIF-6 verification strip (2 images, raw+mask vs exif_transpose)
    exif6_df = meta_df[(meta_df["split"] == "train") & (meta_df["exif_orientation"] == 6)].sort_values("file_bytes")
    if len(exif6_df) >= 2:
        chosen = exif6_df.iloc[:2]
        cw, ch, hdr = 480, 360, 28
        grid = Image.new("RGB", (cw * 2 + 12, (ch + hdr) * 2 + 12), (16, 16, 20))
        draw = ImageDraw.Draw(grid)
        for r_i, (_, row) in enumerate(chosen.iterrows()):
            iid = row["image_id"]
            p = Path(row["path"])
            left_im = _render_gt_overlay(p, ann_lookup[iid], cw, ch)
            with Image.open(p) as raw_im:
                trans_im = ImageOps.exif_transpose(raw_im).convert("RGB")
            right_im, _, _, _ = _letterbox_image(trans_im, cw, ch)
            y_off = r_i * (ch + hdr + 4)
            grid.paste(left_im, (0, y_off + hdr))
            grid.paste(right_im, (cw + 8, y_off + hdr))
            draw.text((4, y_off + 6), f"{iid[:14]} RAW+GT ({row['width']}x{row['height']}) [R=1 G=2 B=3 Y=4]", fill=(255, 255, 255), font=font)
            draw.text((cw + 12, y_off + 6), f"{iid[:14]} EXIF-Transposed ({trans_im.size[0]}x{trans_im.size[1]})", fill=(200, 220, 255), font=font)
        grid.save(cfg.AUDIT_DIR / "exif6_verification.png")

    # 2. Train GT overlay grid (3x4 = 12 diverse images)
    tr = meta_df[meta_df["split"] == "train"].copy()
    selected_tr: list[tuple[str, str]] = []
    used_ids: set[str] = set()

    def _pick_tr(cond_df: pd.DataFrame, label: str, sort_col: str | None = None, ascending: bool = True) -> None:
        sub = cond_df[~cond_df["image_id"].isin(used_ids)]
        if sort_col is not None and len(sub) > 0:
            sub = sub.sort_values(sort_col, ascending=ascending)
        if len(sub) > 0:
            iid = str(sub.iloc[0]["image_id"])
            used_ids.add(iid)
            selected_tr.append((iid, label))

    _pick_tr(tr, "min_segs", "n_segs", True)
    _pick_tr(tr[tr["cat_combo"] == "1+2+3+4"].assign(dist=(tr["n_segs"] - 37).abs()), "median_4cls", "dist", True)
    _pick_tr(tr, "max_segs", "n_segs", False)
    _pick_tr(tr[tr["n_cat1"] == 0], "no_cat1_a", "n_segs", False)
    _pick_tr(tr[tr["n_cat1"] == 0], "no_cat1_b", "n_segs", True)
    _pick_tr(tr[tr["n_cat3"] == 0], "no_cat3", "n_segs", False)
    _pick_tr(tr[tr["orig_mode"] == "L"], "gray_L", "n_segs", False)
    _pick_tr(tr[tr["orig_mode"] == "RGBA"], "mode_RGBA")
    _pick_tr(tr, "max_cat3", "n_cat3", False)
    _pick_tr(tr, "max_cat4", "n_cat4", False)
    _pick_tr(tr, "high_cat2", "n_cat2", False)
    _pick_tr(tr, "high_AR", "aspect_ratio", False)

    cw, ch, hdr = 440, 320, 30
    grid_tr = Image.new("RGB", (cw * 4 + 18, (ch + hdr) * 3 + 18), (16, 16, 20))
    draw_tr = ImageDraw.Draw(grid_tr)
    tr_by_id = tr.set_index("image_id")
    for idx, (iid, tag) in enumerate(selected_tr[:12]):
        r_i, c_i = divmod(idx, 4)
        row = tr_by_id.loc[iid]
        cell = _render_gt_overlay(Path(row["path"]), ann_lookup[iid], cw, ch)
        x_off = c_i * (cw + 4) + 2
        y_off = r_i * (ch + hdr + 4) + 2
        grid_tr.paste(cell, (x_off, y_off + hdr))
        title = (
            f"[{tag}] {iid[:10]} {int(row['width'])}x{int(row['height'])} "
            f"c=({int(row['n_cat1'])},{int(row['n_cat2'])},{int(row['n_cat3'])},{int(row['n_cat4'])})"
        )
        draw_tr.text((x_off + 4, y_off + 8), title, fill=(255, 255, 255), font=font)
    grid_tr.save(cfg.AUDIT_DIR / "train_gt_overlay_grid.png")

    # 3. Test corruptions grid (4x4 = 16 distinct extreme/regime samples)
    te = meta_df[meta_df["split"] == "test"].copy()
    selected_te: list[tuple[str, str]] = []
    used_te: set[str] = set()

    def _pick_te(cond_df: pd.DataFrame, label: str, sort_col: str, ascending: bool, k: int = 1) -> None:
        sub = cond_df[~cond_df["image_id"].isin(used_te)].sort_values(sort_col, ascending=ascending)
        for i in range(min(k, len(sub))):
            iid = str(sub.iloc[i]["image_id"])
            used_te.add(iid)
            selected_te.append((iid, label))

    _pick_te(te, "low_lap_blur", "native_laplacian_var", True, 2)
    _pick_te(te, "high_hf_noise", "native_hf_noise", False, 2)
    _pick_te(te, "dark_luma", "luma_mean", True, 2)
    _pick_te(te, "bright_luma", "luma_mean", False, 2)
    _pick_te(te, "corner_black", "corner_black_frac", False, 2)
    _pick_te(te, "black_blk_occ", "black_block_frac", False, 2)
    _pick_te(te[te["is_square_1024"] == 1], "sq1024_border", "border_black_frac", False, 1)
    _pick_te(te[te["is_square_1024"] == 1], "sq1024_low_var", "luma_std", True, 1)
    _pick_te(te, "wide_AR", "aspect_ratio", False, 1)
    _pick_te(te[te["is_effectively_gray"] == 1] if (te["is_effectively_gray"] == 1).any() else te, "gray_or_tall", "aspect_ratio", True, 1)

    cw, ch, hdr = 380, 270, 30
    grid_te = Image.new("RGB", (cw * 4 + 18, (ch + hdr) * 4 + 18), (16, 16, 20))
    draw_te = ImageDraw.Draw(grid_te)
    te_by_id = te.set_index("image_id")
    for idx, (iid, tag) in enumerate(selected_te[:16]):
        r_i, c_i = divmod(idx, 4)
        row = te_by_id.loc[iid]
        with Image.open(Path(row["path"])) as im:
            cell, _, _, _ = _letterbox_image(im.convert("RGB"), cw, ch)
        x_off = c_i * (cw + 4) + 2
        y_off = r_i * (ch + hdr + 4) + 2
        grid_te.paste(cell, (x_off, y_off + hdr))
        title = (
            f"[{tag}] {iid[:10]} {int(row['width'])}x{int(row['height'])} "
            f"lum={row['luma_mean']:.0f} lap={row['native_laplacian_var']:.0f} hf={row['native_hf_noise']:.1f}"
        )
        draw_te.text((x_off + 4, y_off + 8), title, fill=(255, 255, 255), font=font)
    grid_te.save(cfg.AUDIT_DIR / "test_corruptions_grid.png")

    # 4. Optional near-duplicate pair strip if any pair >= 0.85
    high_dups = dup_df[dup_df["d4_ncc"] >= 0.85]
    if len(high_dups) > 0:
        meta_by_id = meta_df.set_index("image_id")
        show_dups = high_dups.head(4)
        cw, ch, hdr = 360, 260, 28
        grid_d = Image.new("RGB", (cw * 2 + 12, (ch + hdr) * len(show_dups) + 12), (16, 16, 20))
        draw_d = ImageDraw.Draw(grid_d)
        for r_i, (_, drow) in enumerate(show_dups.iterrows()):
            ia, ib = drow["image_id_a"], drow["image_id_b"]
            with Image.open(Path(meta_by_id.loc[ia, "path"])) as ima:
                ca, _, _, _ = _letterbox_image(ima.convert("RGB"), cw, ch)
            with Image.open(Path(meta_by_id.loc[ib, "path"])) as imb:
                cb, _, _, _ = _letterbox_image(imb.convert("RGB"), cw, ch)
            y_off = r_i * (ch + hdr + 4) + 2
            grid_d.paste(ca, (2, y_off + hdr))
            grid_d.paste(cb, (cw + 8, y_off + hdr))
            draw_d.text(
                (4, y_off + 6),
                f"[{drow['pair_type']}] ncc={drow['d4_ncc']:.4f} tf={drow['best_transform']} | {ia[:10]} vs {ib[:10]}",
                fill=(255, 255, 255),
                font=font,
            )
        grid_d.save(cfg.AUDIT_DIR / "near_dup_pairs.png")


def main() -> None:
    seed_everything(cfg.SEED)

    with timer("Step 1: Annotation Audit"):
        seg_df, ann_img_df, ann_summary = analyze_annotations()
        seg_df.to_parquet(cfg.AUDIT_DIR / "segment_metadata.parquet", index=False)
        print(f"Annotations audited: {len(ann_img_df)} images, {len(seg_df)} segments.")
        print("Overlaps:", ann_summary["overlap_imgs"], "| Empty segs:", ann_summary["empty_mask_segs"], "| Combos:", ann_summary["cat_combos"])

    with timer("Step 2: Streaming Image Forensics"):
        train_paths = {p.stem: p for p in cfg.TRAIN_IMAGES_DIR.iterdir() if p.is_file()}
        test_paths = {p.stem: p for p in cfg.TEST_IMAGES_DIR.iterdir() if p.is_file()}
        assert len(train_paths) == cfg.EXPECTED_TRAIN_IMAGES
        assert len(test_paths) == cfg.EXPECTED_TEST_IMAGES

        img_df, thumbs_32 = stream_image_forensics(train_paths, test_paths)
        meta_df = img_df.merge(ann_img_df, on="image_id", how="left")
        # Verify raw dimensions match annotation size 100%
        tr_sub = meta_df[meta_df["split"] == "train"]
        assert (tr_sub["height"] == tr_sub["ann_h"]).all() and (tr_sub["width"] == tr_sub["ann_w"]).all(), (
            "Mismatch between raw image size and annotation size!"
        )
        meta_df.to_parquet(cfg.IMAGE_META_PATH, index=False)
        print(f"Saved image_metadata.parquet with shape {meta_df.shape}")

    with timer("Step 3: D4-Invariant Near-Duplicate Audit"):
        dup_df, dup_summary = d4_near_duplicate_audit(meta_df, thumbs_32)
        dup_df.to_csv(cfg.AUDIT_DIR / "near_duplicates.csv", index=False)
        print("Near-dup NN stats:", json.dumps(dup_summary["nn_stats"], indent=2))
        print("Pair counts >= 0.85:", dup_summary["pair_counts_ge_085"])
        print("Pair counts >= 0.90:", dup_summary["pair_counts_ge_090"])

    with timer("Step 4: 3-Tier Adversarial Validation"):
        adv_summary = run_adversarial_validation(meta_df)
        for tier in ("TierA_All", "TierB_Visual_Geom", "TierC_Photometric_Only"):
            t = adv_summary[tier]
            print(
                f"  {tier}: OOF ROC-AUC = {t['oof_roc_auc']:.5f} "
                f"(fold mean {t['fold_auc_mean']:.5f} ± {t['fold_auc_std']:.5f})"
            )
            print("    Top-8 gain:", [(x["feature"], round(x["gain"], 1)) for x in t["top_features"][:8]])
        print("Corruption rates:", json.dumps(adv_summary["corruption_rates"], indent=2))

    with timer("Step 5: Visual Verification Contact Sheets"):
        build_visual_audits(meta_df, dup_df)

    full_summary = {
        "annotations": ann_summary,
        "near_duplicates": dup_summary,
        "adversarial_validation": adv_summary,
        "train_formats": meta_df[meta_df["split"] == "train"]["ext"].value_counts().to_dict(),
        "test_formats": meta_df[meta_df["split"] == "test"]["ext"].value_counts().to_dict(),
        "train_modes": meta_df[meta_df["split"] == "train"]["orig_mode"].value_counts().to_dict(),
        "test_modes": meta_df[meta_df["split"] == "test"]["orig_mode"].value_counts().to_dict(),
        "train_exif_orientations": {
            str(k): int(v)
            for k, v in meta_df[meta_df["split"] == "train"]["exif_orientation"].value_counts().items()
        },
        "test_exif_orientations": {
            str(k): int(v)
            for k, v in meta_df[meta_df["split"] == "test"]["exif_orientation"].value_counts().items()
        },
    }
    with open(cfg.EDA_SUMMARY_PATH, "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"Saved full EDA summary to {cfg.EDA_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
