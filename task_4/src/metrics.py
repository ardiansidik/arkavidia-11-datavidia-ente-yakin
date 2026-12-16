"""Exact COCO Uncompressed RLE, Panoptic Quality (PQ) Evaluator, Query Decoder & Submission Validator."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg

csv.field_size_limit(sys.maxsize)


def _encode_flat_rle(pixels_1d: np.ndarray) -> list[int]:
    """Encode a flat 1D uint8/bool column-major pixel array into COCO uncompressed RLE."""
    n = int(pixels_1d.size)
    if n == 0:
        return [0]
    diff_idx = np.flatnonzero(pixels_1d[1:] != pixels_1d[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), diff_idx))
    ends = np.concatenate((diff_idx, np.array([n], dtype=np.int64)))
    lengths = (ends - starts).tolist()
    if int(pixels_1d[0]) != 0:
        lengths = [0] + lengths
    return [int(x) for x in lengths]


def encode_rle(mask: np.ndarray) -> list[int]:
    """Vectorized column-major uncompressed COCO RLE matching the official competition function bit-for-bit."""
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    return _encode_flat_rle(pixels)


def decode_rle(counts: list[int] | np.ndarray, h: int, w: int) -> np.ndarray:
    """Decode uncompressed column-major COCO RLE into a 2D uint8 binary mask (H, W)."""
    c = np.asarray(counts, dtype=np.int64)
    assert int(c.sum()) == h * w, f"RLE sum {int(c.sum())} != {h * w}"
    vals = np.zeros(len(c), dtype=np.uint8)
    vals[1::2] = 1
    return np.repeat(vals, c).reshape((w, h)).T


def segments_to_panoptic_map(
    segments: list[dict[str, Any]],
    h: int,
    w: int,
    check_overlap: bool = True,
) -> tuple[np.ndarray, dict[int, int]]:
    """Convert JSON segment list into an int32 panoptic ID map (H, W) via direct 1D run assignment."""
    n_px = int(h) * int(w)
    pan_flat = np.zeros(n_px, dtype=np.int32)
    seg_id_to_cat: dict[int, int] = {}
    for seg_id, seg in enumerate(segments, start=1):
        cid = int(seg["category_id"])
        sh, sw = seg["segmentation"]["size"]
        assert (int(sh), int(sw)) == (h, w), f"Segment size {(sh, sw)} != {(h, w)}"
        c = np.asarray(seg["segmentation"]["counts"], dtype=np.int64)
        assert int(c.sum()) == n_px, f"RLE sum {int(c.sum())} != {n_px}"
        ends = np.cumsum(c)
        fg_starts = ends[0:-1:2]
        fg_ends = ends[1::2]
        for s, e in zip(fg_starts.tolist(), fg_ends.tolist()):
            if e <= s:
                continue
            if check_overlap and np.any(pan_flat[s:e] > 0):
                raise AssertionError("Overlapping masks detected while building panoptic map!")
            pan_flat[s:e] = seg_id
        seg_id_to_cat[seg_id] = cid
    return pan_flat.reshape((w, h)).T.copy(), seg_id_to_cat


def panoptic_map_to_segments(
    pan_map: np.ndarray,
    seg_id_to_cat: dict[int, int],
    stuff_classes: tuple[int, ...] = cfg.STUFF_CLASSES,
) -> list[dict[str, Any]]:
    """Serialize a non-overlapping panoptic ID map into official JSON segments (fusing Stuff classes)."""
    h, w = pan_map.shape
    if pan_map.size == 0:
        return []

    uniq_ids = np.unique(pan_map)
    uniq_ids = uniq_ids[uniq_ids > 0]
    if len(uniq_ids) == 0:
        return []

    stuff_set = set(stuff_classes)
    stuff_ids_by_cat: dict[int, list[int]] = defaultdict(list)
    thing_ids: list[int] = []
    for raw_sid in uniq_ids.tolist():
        cid = seg_id_to_cat.get(int(raw_sid), None)
        if cid is None:
            continue
        if cid in stuff_set:
            stuff_ids_by_cat[cid].append(int(raw_sid))
        else:
            thing_ids.append(int(raw_sid))

    # Build a dense local map so scipy.ndimage.find_objects allocates minimal slots
    dense_map = np.zeros((h, w), dtype=np.int32)
    dense_to_cat: dict[int, int] = {}
    next_id = 1
    for cid in sorted(stuff_ids_by_cat):
        sids = stuff_ids_by_cat[cid]
        if len(sids) == 1:
            dense_map[pan_map == sids[0]] = next_id
        else:
            dense_map[np.isin(pan_map, sids)] = next_id
        dense_to_cat[next_id] = cid
        next_id += 1

    # Remap Thing IDs via fast lookup array if max(thing_ids) is small
    if thing_ids:
        max_raw = int(max(thing_ids))
        if max_raw <= 100_000:
            lut = np.zeros(max_raw + 1, dtype=np.int32)
            for raw_sid in thing_ids:
                lut[raw_sid] = next_id
                dense_to_cat[next_id] = int(seg_id_to_cat[raw_sid])
                next_id += 1
            thing_mask = (pan_map > 0) & (pan_map <= max_raw)
            mapped = lut[pan_map[thing_mask]]
            keep_m = mapped > 0
            if np.any(keep_m):
                ys, xs = np.nonzero(thing_mask)
                dense_map[ys[keep_m], xs[keep_m]] = mapped[keep_m]
        else:
            for raw_sid in thing_ids:
                dense_map[pan_map == raw_sid] = next_id
                dense_to_cat[next_id] = int(seg_id_to_cat[raw_sid])
                next_id += 1

    dense_T = np.ascontiguousarray(dense_map.T)
    slices_T = find_objects(dense_T)
    segments: list[dict[str, Any]] = []
    for d_id, sl in enumerate(slices_T, start=1):
        if sl is None:
            continue
        cid = dense_to_cat.get(d_id)
        if cid is None:
            continue
        x1 = int(sl[0].start)
        x2 = int(sl[0].stop)
        sub_cols_T = dense_T[x1:x2] == d_id
        if not np.any(sub_cols_T):
            continue
        counts = _encode_flat_rle(sub_cols_T.reshape(-1))
        lead_zeros = x1 * h
        trail_zeros = (w - x2) * h
        if lead_zeros > 0:
            counts[0] += lead_zeros
        if trail_zeros > 0:
            if len(counts) % 2 == 1:
                counts[-1] += trail_zeros
            else:
                counts.append(trail_zeros)
        segments.append(
            {
                "category_id": int(cid),
                "segmentation": {
                    "size": [int(h), int(w)],
                    "counts": counts,
                },
            }
        )
    return segments


def _match_panoptic_maps(
    gt_pan: np.ndarray,
    gt_cat: dict[int, int],
    pred_pan: np.ndarray,
    pred_cat: dict[int, int],
    iou_thresh: float = cfg.IOU_MATCH_THRESHOLD,
) -> dict[int, tuple[int, int, int, float]]:
    """Compute per-class (tp, fp, fn, iou_sum) for one image from non-overlapping panoptic ID maps."""
    gt_ids, gt_counts = np.unique(gt_pan, return_counts=True)
    gt_areas = {int(i): int(c) for i, c in zip(gt_ids, gt_counts) if i > 0 and int(i) in gt_cat}

    pred_ids, pred_counts = np.unique(pred_pan, return_counts=True)
    pred_areas = {int(i): int(c) for i, c in zip(pred_ids, pred_counts) if i > 0 and int(i) in pred_cat}

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    tp_by_cat: dict[int, int] = defaultdict(int)
    iou_sum_by_cat: dict[int, float] = defaultdict(float)

    both = (gt_pan > 0) & (pred_pan > 0)
    if np.any(both) and pred_areas:
        offset = int(max(pred_areas.keys())) + 1
        pairs = gt_pan[both].astype(np.int64) * offset + pred_pan[both].astype(np.int64)
        uniq_pairs, inters = np.unique(pairs, return_counts=True)
        for p_code, inter in zip(uniq_pairs.tolist(), inters.tolist()):
            g_id = int(p_code // offset)
            p_id = int(p_code % offset)
            c_g = gt_cat.get(g_id)
            c_p = pred_cat.get(p_id)
            if c_g is None or c_p is None or c_g != c_p:
                continue
            if g_id in matched_gt or p_id in matched_pred:
                continue
            union = gt_areas[g_id] + pred_areas[p_id] - int(inter)
            if union <= 0:
                continue
            iou = float(inter) / float(union)
            if iou > iou_thresh:
                matched_gt.add(g_id)
                matched_pred.add(p_id)
                tp_by_cat[c_g] += 1
                iou_sum_by_cat[c_g] += iou

    fp_by_cat: dict[int, int] = defaultdict(int)
    for p_id in pred_areas:
        if p_id not in matched_pred:
            fp_by_cat[pred_cat[p_id]] += 1

    fn_by_cat: dict[int, int] = defaultdict(int)
    for g_id in gt_areas:
        if g_id not in matched_gt:
            fn_by_cat[gt_cat[g_id]] += 1

    all_cats = set(tp_by_cat) | set(fp_by_cat) | set(fn_by_cat)
    out: dict[int, tuple[int, int, int, float]] = {}
    for c in all_cats:
        out[c] = (tp_by_cat[c], fp_by_cat[c], fn_by_cat[c], iou_sum_by_cat[c])
    return out


def finalize_pq_report(
    tot_tp: dict[int, int],
    tot_fp: dict[int, int],
    tot_fn: dict[int, int],
    tot_iou: dict[int, float],
    per_image_pqs: list[float],
    n_images: int,
) -> dict[str, Any]:
    """Compute dataset PQ/SQ/RQ and per-class breakdown from accumulated streaming totals."""
    active_classes = sorted(set(tot_tp) | set(tot_fp) | set(tot_fn))
    per_class: dict[int, dict[str, float | int]] = {}
    if not active_classes:
        dataset_pq = 1.0
        dataset_sq = 1.0
        dataset_rq = 1.0
    else:
        pqs, sqs, rqs = [], [], []
        for c in active_classes:
            tp = tot_tp[c]
            fp = tot_fp[c]
            fn = tot_fn[c]
            iou_s = tot_iou[c]
            denom = tp + 0.5 * fp + 0.5 * fn
            pq_c = iou_s / denom if denom > 0 else 0.0
            sq_c = iou_s / tp if tp > 0 else 0.0
            rq_c = tp / denom if denom > 0 else 0.0
            pqs.append(pq_c)
            sqs.append(sq_c)
            rqs.append(rq_c)
            per_class[c] = {
                "pq": float(pq_c),
                "sq": float(sq_c),
                "rq": float(rq_c),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
            }
        dataset_pq = float(np.mean(pqs))
        dataset_sq = float(np.mean(sqs))
        dataset_rq = float(np.mean(rqs))

    return {
        "dataset_pq": float(dataset_pq),
        "dataset_sq": float(dataset_sq),
        "dataset_rq": float(dataset_rq),
        "image_mean_pq": float(np.mean(per_image_pqs)) if per_image_pqs else 1.0,
        "per_class": per_class,
        "n_images": int(n_images),
    }


def compute_panoptic_quality_from_maps(
    img_ids: list[str],
    gt_maps: dict[str, tuple[np.ndarray, dict[int, int]]],
    pred_maps: dict[str, tuple[np.ndarray, dict[int, int]]],
) -> dict[str, Any]:
    """Compute exact dataset-level and image-mean Panoptic Quality from panoptic ID maps."""
    tot_tp: dict[int, int] = defaultdict(int)
    tot_fp: dict[int, int] = defaultdict(int)
    tot_fn: dict[int, int] = defaultdict(int)
    tot_iou: dict[int, float] = defaultdict(float)
    per_image_pqs: list[float] = []

    for iid in img_ids:
        gt_pan, gt_cat = gt_maps[iid]
        pred_pan, pred_cat = pred_maps[iid]
        stats = _match_panoptic_maps(gt_pan, gt_cat, pred_pan, pred_cat)

        if not stats:
            per_image_pqs.append(1.0)
            continue

        img_pqs = []
        for c, (tp, fp, fn, iou_s) in stats.items():
            tot_tp[c] += tp
            tot_fp[c] += fp
            tot_fn[c] += fn
            tot_iou[c] += iou_s
            denom = tp + 0.5 * fp + 0.5 * fn
            img_pqs.append(iou_s / denom if denom > 0 else 0.0)
        per_image_pqs.append(float(np.mean(img_pqs)))

    return finalize_pq_report(tot_tp, tot_fp, tot_fn, tot_iou, per_image_pqs, len(img_ids))


def compute_panoptic_quality(
    gt_by_id: dict[str, list[dict[str, Any]]],
    pred_by_id: dict[str, list[dict[str, Any]]],
    img_sizes: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Stream RLE segments 1 image at a time to compute exact official PQ without high RAM usage."""
    tot_tp: dict[int, int] = defaultdict(int)
    tot_fp: dict[int, int] = defaultdict(int)
    tot_fn: dict[int, int] = defaultdict(int)
    tot_iou: dict[int, float] = defaultdict(float)
    per_image_pqs: list[float] = []

    img_ids = sorted(img_sizes.keys())
    for iid in img_ids:
        h, w = img_sizes[iid]
        gt_pan, gt_cat = segments_to_panoptic_map(gt_by_id.get(iid, []), h, w, check_overlap=True)
        pred_pan, pred_cat = segments_to_panoptic_map(pred_by_id.get(iid, []), h, w, check_overlap=True)
        stats = _match_panoptic_maps(gt_pan, gt_cat, pred_pan, pred_cat)
        del gt_pan, pred_pan

        if not stats:
            per_image_pqs.append(1.0)
            continue

        img_pqs = []
        for c, (tp, fp, fn, iou_s) in stats.items():
            tot_tp[c] += tp
            tot_fp[c] += fp
            tot_fn[c] += fn
            tot_iou[c] += iou_s
            denom = tp + 0.5 * fp + 0.5 * fn
            img_pqs.append(iou_s / denom if denom > 0 else 0.0)
        per_image_pqs.append(float(np.mean(img_pqs)))

    return finalize_pq_report(tot_tp, tot_fp, tot_fn, tot_iou, per_image_pqs, len(img_ids))


def decode_panoptic_from_queries(
    class_logits: np.ndarray,
    mask_probs: np.ndarray,
    orig_h: int,
    orig_w: int,
    score_thresh_by_cat: dict[int, float] | None = None,
    mask_thresh: float = 0.5,
    overlap_thresh: float = 0.5,
    min_area_by_cat: dict[int, int] | None = None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Convert Mask2Former raw query logits (Q, 5) and mask probs (Q, Hm, Wm) to panoptic ID map."""
    if score_thresh_by_cat is None:
        score_thresh_by_cat = {1: 0.40, 2: 0.50, 3: 0.50, 4: 0.50}
    if min_area_by_cat is None:
        min_area_by_cat = {1: 200, 2: 16, 3: 50, 4: 12}

    # Numerically stable softmax over [0, 1, 2, 3, 4=no_object]
    shifted = class_logits.astype(np.float32) - np.max(class_logits.astype(np.float32), axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    best_cls = np.argmax(probs, axis=-1)
    best_score = np.max(probs, axis=-1)

    keep_indices = []
    for q_idx in range(len(best_cls)):
        cls_idx = int(best_cls[q_idx])
        if cls_idx >= 4:
            continue
        cat_id = cls_idx + 1
        if float(best_score[q_idx]) >= float(score_thresh_by_cat.get(cat_id, 0.5)):
            keep_indices.append(q_idx)

    if not keep_indices:
        return np.zeros((orig_h, orig_w), dtype=np.int32), {}

    keep_arr = np.asarray(keep_indices, dtype=np.int64)
    cur_scores = best_score[keep_arr].astype(np.float32)
    cur_cats = (best_cls[keep_arr] + 1).astype(np.int32)
    cur_masks = mask_probs[keep_arr].astype(np.float32)

    _, hm, wm = cur_masks.shape
    weighted = cur_scores[:, None, None] * cur_masks
    winner = np.argmax(weighted, axis=0)
    winner_mprob = np.take_along_axis(cur_masks, winner[None, :, :], axis=0)[0]
    raw_pan = np.where(winner_mprob >= mask_thresh, winner + 1, 0).astype(np.int32)

    scale_area = float(orig_h * orig_w) / float(max(1, hm * wm))
    small_pan = np.zeros((hm, wm), dtype=np.int32)
    seg_id_to_cat: dict[int, int] = {}
    next_id = 1

    # Merge all Stuff (Cat 1) winning pixels into one unified segment
    stuff_q_indices = [i for i, c in enumerate(cur_cats.tolist()) if c in cfg.STUFF_CLASSES]
    if stuff_q_indices:
        stuff_mask = np.isin(raw_pan, [i + 1 for i in stuff_q_indices])
        stuff_area_orig = float(stuff_mask.sum()) * scale_area
        if stuff_area_orig >= float(min_area_by_cat.get(1, 0)):
            small_pan[stuff_mask] = next_id
            seg_id_to_cat[next_id] = 1
            next_id += 1

    # Process Thing queries (Cat 2, 3, 4) with overlap_thresh and min_area checks
    for i, cat in enumerate(cur_cats.tolist()):
        if cat in cfg.STUFF_CLASSES:
            continue
        orig_mask_area = float(np.sum(cur_masks[i] >= mask_thresh))
        if orig_mask_area <= 0.0:
            continue
        surv_mask = raw_pan == (i + 1)
        surv_area = float(np.sum(surv_mask))
        if surv_area <= 0.0:
            continue
        if (surv_area / orig_mask_area) < overlap_thresh:
            continue
        if (surv_area * scale_area) < float(min_area_by_cat.get(cat, 0)):
            continue
        small_pan[surv_mask] = next_id
        seg_id_to_cat[next_id] = int(cat)
        next_id += 1

    if not seg_id_to_cat:
        return np.zeros((orig_h, orig_w), dtype=np.int32), {}

    # Exact nearest-neighbor resize from (hm, wm) -> (orig_h, orig_w)
    yi = (np.arange(orig_h, dtype=np.int64) * hm) // orig_h
    xi = (np.arange(orig_w, dtype=np.int64) * wm) // orig_w
    final_pan = small_pan[np.ix_(yi, xi)].astype(np.int32)

    present_ids = set(np.unique(final_pan).tolist()) - {0}
    seg_id_to_cat = {sid: cid for sid, cid in seg_id_to_cat.items() if sid in present_ids}
    return final_pan, seg_id_to_cat


def _check_rle_overlap_1d(segments: list[dict[str, Any]]) -> int:
    """Fast 1D interval sweep to detect any overlapping pixels among RLE segments."""
    intervals = []
    for seg in segments:
        c = np.asarray(seg["segmentation"]["counts"], dtype=np.int64)
        ends = np.cumsum(c)
        fs = ends[0:-1:2]
        fe = ends[1::2]
        nz = fe > fs
        if np.any(nz):
            intervals.append(np.stack([fs[nz], fe[nz]], axis=1))
    if len(intervals) <= 1:
        return 0
    all_iv = np.concatenate(intervals, axis=0)
    if len(all_iv) <= 1:
        return 0
    all_iv = all_iv[np.argsort(all_iv[:, 0], kind="mergesort")]
    max_end = np.maximum.accumulate(all_iv[:-1, 1])
    ov_lens = np.maximum(0, np.minimum(max_end, all_iv[1:, 1]) - all_iv[1:, 0])
    return int(ov_lens.sum())


def validate_submission_csv(
    sub_path: Path | str,
    sample_sub_path: Path | str,
    test_sizes: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Run strict Kaggle submission validation (alignment, RLE schema, non-empty, non-overlapping, Stuff<=1)."""
    sub_path = Path(sub_path)
    sample_sub_path = Path(sample_sub_path)

    sub_df = pd.read_csv(sub_path)
    sample_df = pd.read_csv(sample_sub_path)

    assert len(sub_df) == len(sample_df), f"Row count mismatch: {len(sub_df)} != {len(sample_df)}"
    assert list(sub_df.columns) == list(sample_df.columns), (
        f"Column mismatch: {list(sub_df.columns)} != {list(sample_df.columns)}"
    )
    assert (sub_df[cfg.ID_COL].values == sample_df[cfg.ID_COL].values).all(), "image_id alignment mismatch!"
    assert not sub_df.isna().any().any(), "NaN values detected in submission!"

    total_segs = 0
    empty_imgs = 0
    cat_counts: dict[int, int] = defaultdict(int)
    segs_per_img: list[int] = []

    for iid, raw_json in zip(sub_df[cfg.ID_COL].tolist(), sub_df[cfg.TARGET_COL].tolist()):
        assert isinstance(raw_json, str), f"Non-string segments for {iid}"
        segs = json.loads(raw_json)
        assert isinstance(segs, list), f"segments must be a JSON list for {iid}"
        exp_h, exp_w = test_sizes[iid]
        segs_per_img.append(len(segs))
        if len(segs) == 0:
            empty_imgs += 1
            continue

        cat1_cnt = 0
        for seg in segs:
            cid = int(seg["category_id"])
            assert cid in cfg.ALL_CLASSES, f"Invalid category_id {cid} in {iid}"
            if cid in cfg.STUFF_CLASSES:
                cat1_cnt += 1
            segm = seg["segmentation"]
            sh, sw = segm["size"]
            assert (int(sh), int(sw)) == (exp_h, exp_w), f"Size {(sh, sw)} != {(exp_h, exp_w)} for {iid}"
            counts = segm["counts"]
            assert isinstance(counts, list) and len(counts) > 0, f"Empty counts in {iid}"
            assert all(isinstance(x, int) and x >= 0 for x in counts), f"Non-int/negative RLE run in {iid}"
            assert sum(counts) == exp_h * exp_w, f"RLE sum {sum(counts)} != {exp_h * exp_w} in {iid}"
            fg_area = sum(counts[1::2])
            assert fg_area > 0, f"Empty foreground mask detected in {iid}"
            cat_counts[cid] += 1
            total_segs += 1

        assert cat1_cnt <= 1, f"Multiple Cat 1 (Stuff) segments ({cat1_cnt}) in {iid}"
        ov_px = _check_rle_overlap_1d(segs)
        assert ov_px == 0, f"Overlapping pixels ({ov_px}) detected in {iid}"

    return {
        "n_rows": len(sub_df),
        "total_segments": int(total_segs),
        "empty_images": int(empty_imgs),
        "mean_segs_per_img": float(np.mean(segs_per_img)),
        "max_segs_per_img": int(max(segs_per_img)) if segs_per_img else 0,
        "cat_counts": dict(sorted(cat_counts.items())),
    }
