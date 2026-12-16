"""Multi-Model Panoptic Proposal Fusion, Nested-CV Threshold Tuning, and Kaggle Ensemble Generator."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from shared.utils import safe_save_csv_df, safe_write_text
from task_4.src.corruptions import (
    apply_val_corruption,
    apply_val_corruption_v2,
    apply_val_corruption_v3,
    build_val_v2_recipes,
    build_val_v3_recipes,
)
from task_4.src.dataset import build_or_load_panoptic_cache, load_cached_sample, resolve_image_path
from task_4.src.metrics import (
    _match_panoptic_maps,
    compute_panoptic_quality,
    compute_panoptic_quality_from_maps,
    finalize_pq_report,
    panoptic_map_to_segments,
    validate_submission_csv,
)

csv.field_size_limit(sys.maxsize)

CONSERVATIVE_THRESHOLDS: dict[int, float] = {1: 0.45, 2: 0.50, 3: 0.45, 4: 0.50}
DEFAULT_MIN_AREAS: dict[int, int] = {1: 200, 2: 16, 3: 50, 4: 12}


def filter_queries_to_proposals(
    cls_l: np.ndarray,
    mp: np.ndarray,
    min_prob: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only non-null candidate queries above min_prob and store masks in compact float16."""
    if len(cls_l) == 0:
        return (
            np.zeros((0, cls_l.shape[1] if cls_l.ndim == 2 else 5), dtype=np.float32),
            np.zeros((0, mp.shape[1], mp.shape[2]), dtype=np.float16),
        )
    c_f = cls_l.astype(np.float32)
    shifted = c_f - np.max(c_f, axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    best_cls = np.argmax(probs, axis=-1)
    best_score = np.max(probs, axis=-1)
    keep = (best_cls < 4) & (best_score >= float(min_prob))
    if not np.any(keep):
        return (
            np.zeros((0, cls_l.shape[1]), dtype=np.float32),
            np.zeros((0, mp.shape[1], mp.shape[2]), dtype=np.float16),
        )
    return cls_l[keep].astype(np.float32), mp[keep].astype(np.float16)


def _resize_mask_probs_batch(mp: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize (Q, H, W) mask probabilities smoothly to (Q, target_h, target_w)."""
    if mp.shape[0] == 0:
        return np.zeros((0, target_h, target_w), dtype=np.float32)
    if mp.shape[1] == target_h and mp.shape[2] == target_w:
        return mp.astype(np.float32, copy=False)
    t = torch.from_numpy(mp.astype(np.float32, copy=False)).unsqueeze(0)
    out = F.interpolate(t, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    return out[0].numpy()


def fuse_multi_view_proposals(
    view_entries: list[tuple[float, str, np.ndarray, np.ndarray]],
    orig_h: int,
    orig_w: int,
    score_thresh_by_cat: dict[int, float] | None = None,
    mask_thresh: float = 0.50,
    cluster_iou: float = 0.50,
    overlap_thresh: float = 0.50,
    min_area_by_cat: dict[int, int] | None = None,
    single_view_penalty: float = 0.72,
    return_stats: bool = False,
    min_things_floor: int = 0,
    floor_scale: float = 0.78,
    floor_min_th: float = 0.40,
    floor_max_things: int = 12,
) -> tuple[Any, ...]:
    """Fuse multi-model / multi-TTA panoptic query proposals into a single valid panoptic map.

    Args:
        view_entries: List of (weight, view_id, cls_logits (Q,5), mask_probs (Q,Hv,Wv) in unflipped orig space).
        single_view_penalty: Score multiplier floor when only 1 view/model supports an instance (prevents FPs).
    """
    if score_thresh_by_cat is None:
        score_thresh_by_cat = CONSERVATIVE_THRESHOLDS
    if min_area_by_cat is None:
        min_area_by_cat = DEFAULT_MIN_AREAS

    empty_stats: dict[str, Any] = {
        "n_views": len(view_entries),
        "n_segs": 0,
        "n_things": 0,
        "has_stuff": False,
        "stuff_area_frac": 0.0,
        "mean_thing_support": 0.0,
        "mean_consensus_score": 0.0,
        "n_cats_present": 0,
    }
    if not view_entries:
        empty = (np.zeros((orig_h, orig_w), dtype=np.int32), {})
        return (*empty, empty_stats) if return_stats else empty

    hm_c = max((int(mp.shape[1]) for _, _, _, mp in view_entries if mp.ndim == 3 and mp.shape[1] > 0), default=0)
    wm_c = max((int(mp.shape[2]) for _, _, _, mp in view_entries if mp.ndim == 3 and mp.shape[2] > 0), default=0)
    if hm_c <= 0 or wm_c <= 0:
        empty = (np.zeros((orig_h, orig_w), dtype=np.int32), {})
        return (*empty, empty_stats) if return_stats else empty
    w_total_stuff = sum(max(1e-6, float(wv)) for wv, _, _, _ in view_entries)
    w_total_things = max(
        1e-6, sum(max(1e-6, float(wv)) for wv, vid, _, _ in view_entries if "stuff_only:" not in str(vid))
    )
    n_views = sum(1 for _, vid, _, _ in view_entries if "stuff_only:" not in str(vid))

    def _softmax(logits: np.ndarray) -> np.ndarray:
        c_f = logits.astype(np.float32)
        s = c_f - np.max(c_f, axis=-1, keepdims=True)
        e = np.exp(s)
        return e / np.sum(e, axis=-1, keepdims=True)

    stuff_weighted_sum = np.zeros((hm_c, wm_c), dtype=np.float32)
    stuff_mask_sum = np.zeros((hm_c, wm_c), dtype=np.float32)
    stuff_thresh = float(score_thresh_by_cat.get(1, 0.45))

    # Candidates: (rank_score, w_v, view_id, cid, sc, mask_prob_aligned)
    cands: list[tuple[float, float, str, int, float, np.ndarray]] = []
    min_pre_ratio = 0.72 if n_views > 1 else 1.0

    for w_v, vid, cls_l, mp in view_entries:
        wv = max(1e-6, float(w_v))
        if len(cls_l) == 0 or len(mp) == 0:
            continue
        mp_al = _resize_mask_probs_batch(mp, hm_c, wm_c)
        pr = _softmax(cls_l)
        best_c = np.argmax(pr, axis=-1)
        best_s = np.max(pr, axis=-1)

        # Stuff (Cat 1, idx 0): restrict strictly to queries whose argmax class is Stuff
        stuff_idx = best_c == 0
        if np.any(stuff_idx):
            stuff_p = best_s[stuff_idx]
            stuff_m = mp_al[stuff_idx]
            sw = np.max(stuff_p[:, None, None] * stuff_m, axis=0)
            stuff_weighted_sum += wv * sw
            s_keep = stuff_p >= max(0.20, stuff_thresh * 0.60)
            if np.any(s_keep):
                sm = np.max(stuff_m[s_keep], axis=0)
                stuff_mask_sum += wv * sm

        if "stuff_only:" in str(vid):
            continue
        for q in range(len(best_c)):
            c_idx = int(best_c[q])
            if c_idx == 0 or c_idx >= 4:
                continue
            cid = c_idx + 1
            sc = float(best_s[q])
            cat_th = float(score_thresh_by_cat.get(cid, 0.50))
            eff_floor_th = max(float(floor_min_th), cat_th * float(floor_scale)) if min_things_floor > 0 else cat_th
            pre_th = max(0.20, min(cat_th, eff_floor_th) * min_pre_ratio)
            if sc >= pre_th and np.any(mp_al[q] >= mask_thresh):
                cands.append((wv * sc, wv, str(vid), cid, sc, mp_al[q]))

    stuff_weighted_avg = stuff_weighted_sum / w_total_stuff
    stuff_mask_avg = stuff_mask_sum / w_total_stuff

    # Greedy weighted consensus clustering across distinct views for Things
    cands.sort(key=lambda x: x[0], reverse=True)
    used = [False] * len(cands)
    cands_bin = [(c[5] >= mask_thresh) for c in cands]
    cands_area = [float(np.count_nonzero(b)) for b in cands_bin]
    cat_indices: dict[int, list[int]] = defaultdict(list)
    for k, cand in enumerate(cands):
        cat_indices[cand[3]].append(k)

    # fused_things: (cid, consensus_score, support_frac, fused_mask)
    fused_things: list[tuple[int, float, float, np.ndarray]] = []
    floor_pool: list[tuple[int, float, float, np.ndarray]] = []
    for i, (_, wi, vi, ci, si, mi) in enumerate(cands):
        if used[i]:
            continue
        used[i] = True
        bi = cands_bin[i]
        area_i = cands_area[i]
        if area_i <= 0.0:
            continue

        # Allow at most 1 best-matching proposal from each distinct view_id
        best_per_view: dict[str, tuple[float, int]] = {}
        for j in cat_indices.get(ci, ()):
            if j <= i or used[j]:
                continue
            vj = cands[j][2]
            if vj == vi:
                continue
            bj = cands_bin[j]
            inter = float(np.count_nonzero(bi & bj))
            if inter <= 0.0:
                continue
            union = area_i + cands_area[j] - inter
            if union <= 0.0:
                continue
            iou = inter / union
            if iou > cluster_iou:
                prev = best_per_view.get(vj)
                if prev is None or iou > prev[0]:
                    best_per_view[vj] = (iou, j)

        members = [i] + [idx_j for _, idx_j in best_per_view.values()]
        for idx_j in members:
            used[idx_j] = True

        w_agree = sum(cands[m][1] for m in members)
        ws_sum = sum(cands[m][1] * cands[m][4] for m in members)
        mean_s = ws_sum / max(1e-6, w_agree)
        support = min(1.0, w_agree / max(1e-6, w_total_things))
        if n_views > 1:
            cons_s = mean_s * (float(single_view_penalty) + (1.0 - float(single_view_penalty)) * support)
        else:
            cons_s = mean_s

        cat_th = float(score_thresh_by_cat.get(ci, 0.50))
        rel_th = max(float(floor_min_th), cat_th * float(floor_scale)) if min_things_floor > 0 else cat_th
        if cons_s < min(cat_th, rel_th):
            continue

        if len(members) == 1:
            fused_mask = cands[members[0]][5]
        else:
            fused_mask = np.zeros((hm_c, wm_c), dtype=np.float32)
            for m in members:
                fused_mask += (cands[m][1] * cands[m][4]) * cands[m][5]
            fused_mask /= max(1e-6, ws_sum)
        if np.any(fused_mask >= mask_thresh):
            item = (ci, float(cons_s), float(support), fused_mask)
            if cons_s >= cat_th:
                fused_things.append(item)
            elif min_things_floor > 0 and cons_s >= rel_th:
                floor_pool.append(item)

    if min_things_floor > 0 and len(fused_things) < int(min_things_floor) and floor_pool:
        floor_pool.sort(key=lambda t: t[1], reverse=True)
        need = max(0, int(floor_max_things) - len(fused_things))
        if need > 0:
            fused_things.extend(floor_pool[:need])
            fused_things.sort(key=lambda t: t[1], reverse=True)

    has_stuff_cand = bool(
        np.any((stuff_weighted_avg >= stuff_thresh * mask_thresh) & (stuff_mask_avg >= mask_thresh))
    )
    if not has_stuff_cand and not fused_things:
        empty = (np.zeros((orig_h, orig_w), dtype=np.int32), {})
        return (*empty, empty_stats) if return_stats else empty

    # Cache-friendly 2D winner competition map (exact np.argmax semantics, zero 3D stack allocation)
    valid_masks: list[np.ndarray] = []
    meta_slots: list[tuple[int, float, float]] = []  # (cat_id, cons_score, support)
    best_weight = np.full((hm_c, wm_c), -1.0, dtype=np.float32)
    raw_pan = np.zeros((hm_c, wm_c), dtype=np.int32)
    best_valid = np.zeros((hm_c, wm_c), dtype=bool)

    if has_stuff_cand:
        s_valid = (stuff_weighted_avg >= stuff_thresh * mask_thresh) & (stuff_mask_avg >= mask_thresh)
        valid_masks.append(s_valid)
        meta_slots.append((1, float(np.max(stuff_weighted_avg)), 1.0))
        best_weight = stuff_weighted_avg.copy()
        raw_pan.fill(1)
        best_valid = s_valid.copy()

    for ci, cons_s, sup, fmask in fused_things:
        v_mask = fmask >= mask_thresh
        w_layer = cons_s * fmask
        slot_num = len(meta_slots) + 1
        valid_masks.append(v_mask)
        meta_slots.append((ci, cons_s, sup))
        better = w_layer > best_weight
        if np.any(better):
            best_weight[better] = w_layer[better]
            raw_pan[better] = slot_num
            best_valid[better] = v_mask[better]

    raw_pan[~best_valid] = 0
    surv_counts = np.bincount(raw_pan.ravel(), minlength=len(meta_slots) + 1)

    scale_area = float(orig_h * orig_w) / float(max(1, hm_c * wm_c))
    small_pan = np.zeros((hm_c, wm_c), dtype=np.int32)
    seg_id_to_cat: dict[int, int] = {}
    kept_thing_supports: list[float] = []
    kept_thing_scores: list[float] = []
    has_stuff = False
    stuff_area_frac = 0.0
    next_id = 1

    for slot_idx, (cid, cons_s, sup) in enumerate(meta_slots):
        surv_area = float(surv_counts[slot_idx + 1])
        if surv_area <= 0.0:
            continue
        if cid not in cfg.STUFF_CLASSES:
            orig_a = float(np.count_nonzero(valid_masks[slot_idx]))
            if orig_a <= 0.0 or (surv_area / orig_a) < overlap_thresh:
                continue
        if (surv_area * scale_area) < float(min_area_by_cat.get(cid, 0)):
            continue
        small_pan[raw_pan == (slot_idx + 1)] = next_id
        seg_id_to_cat[next_id] = int(cid)
        if cid in cfg.STUFF_CLASSES:
            has_stuff = True
            stuff_area_frac = surv_area / float(max(1, hm_c * wm_c))
        else:
            kept_thing_supports.append(sup)
            kept_thing_scores.append(cons_s)
        next_id += 1

    if not seg_id_to_cat:
        empty = (np.zeros((orig_h, orig_w), dtype=np.int32), {})
        return (*empty, empty_stats) if return_stats else empty

    if (hm_c, wm_c) == (orig_h, orig_w):
        final_pan = small_pan
    else:
        yi = (np.arange(orig_h, dtype=np.int64) * hm_c) // orig_h
        xi = (np.arange(orig_w, dtype=np.int64) * wm_c) // orig_w
        final_pan = small_pan[np.ix_(yi, xi)].astype(np.int32)
    present = set(np.unique(final_pan).tolist()) - {0}
    seg_id_to_cat = {sid: cid for sid, cid in seg_id_to_cat.items() if sid in present}

    if not return_stats:
        return final_pan, seg_id_to_cat

    stats = {
        "n_views": n_views,
        "n_segs": len(seg_id_to_cat),
        "n_things": len(kept_thing_supports),
        "has_stuff": has_stuff,
        "stuff_area_frac": float(stuff_area_frac),
        "mean_thing_support": float(np.mean(kept_thing_supports)) if kept_thing_supports else 0.0,
        "mean_consensus_score": float(np.mean(kept_thing_scores)) if kept_thing_scores else 0.0,
        "n_cats_present": len(set(seg_id_to_cat.values())),
    }
    return final_pan, seg_id_to_cat, stats


def _prepare_image_clusters_for_tuning(
    view_entries: list[tuple[float, str, np.ndarray, np.ndarray]],
    orig_h: int,
    orig_w: int,
    single_view_penalty: float = 0.72,
    min_grid_th: float = 0.35,
    mask_thresh: float = 0.50,
    cluster_iou: float = 0.50,
    candidate_stuff_ths: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
) -> tuple[Any, ...] | None:
    """Pre-resize proposals, bitpack Stuff candidates, and tight-crop fused Things (<2MB/img)."""
    if not view_entries:
        return None
    hm_c = max((int(mp.shape[1]) for _, _, _, mp in view_entries if mp.ndim == 3 and mp.shape[1] > 0), default=0)
    wm_c = max((int(mp.shape[2]) for _, _, _, mp in view_entries if mp.ndim == 3 and mp.shape[2] > 0), default=0)
    if hm_c <= 0 or wm_c <= 0:
        return None
    w_total_stuff = sum(max(1e-6, float(wv)) for wv, _, _, _ in view_entries)
    w_total_things = max(
        1e-6, sum(max(1e-6, float(wv)) for wv, vid, _, _ in view_entries if "stuff_only:" not in str(vid))
    )
    n_views = sum(1 for _, vid, _, _ in view_entries if "stuff_only:" not in str(vid))
    min_pre_ratio = 0.72 if n_views > 1 else 1.0
    pre_th_floor = max(0.20, float(min_grid_th) * min_pre_ratio)

    stuff_ths = sorted({round(float(x), 4) for x in candidate_stuff_ths})
    stuff_weighted_sum = np.zeros((hm_c, wm_c), dtype=np.float32)
    stuff_mask_sums = [np.zeros((hm_c, wm_c), dtype=np.float32) for _ in stuff_ths]
    cands: list[tuple[float, float, str, int, float, np.ndarray]] = []
    for w_v, vid, cls_l, mp in view_entries:
        wv = max(1e-6, float(w_v))
        if len(cls_l) == 0 or len(mp) == 0:
            continue
        mp_al = _resize_mask_probs_batch(mp, hm_c, wm_c)
        c_f = cls_l.astype(np.float32)
        s = c_f - np.max(c_f, axis=-1, keepdims=True)
        e = np.exp(s)
        pr = e / np.sum(e, axis=-1, keepdims=True)
        best_c = np.argmax(pr, axis=-1)
        best_s = np.max(pr, axis=-1)

        stuff_idx = best_c == 0
        if np.any(stuff_idx):
            stuff_p = best_s[stuff_idx]
            stuff_m = mp_al[stuff_idx]
            stuff_weighted_sum += wv * np.max(stuff_p[:, None, None] * stuff_m, axis=0)
            for k_st, st_th in enumerate(stuff_ths):
                s_keep = stuff_p >= max(0.20, float(st_th) * 0.60)
                if np.any(s_keep):
                    stuff_mask_sums[k_st] += wv * np.max(stuff_m[s_keep], axis=0)

        if "stuff_only:" in str(vid):
            continue
        for q in range(len(best_c)):
            c_idx = int(best_c[q])
            if c_idx == 0 or c_idx >= 4:
                continue
            cid = c_idx + 1
            sc = float(best_s[q])
            if sc >= pre_th_floor and np.any(mp_al[q] >= mask_thresh):
                cands.append((wv * sc, wv, str(vid), cid, sc, mp_al[q]))

    stuff_weighted_avg = (stuff_weighted_sum / w_total_stuff).astype(np.float16)
    s_valid_packed: dict[float, tuple[np.ndarray, bool]] = {}
    for k_st, st_th in enumerate(stuff_ths):
        s_valid = (stuff_weighted_avg >= float(st_th) * float(mask_thresh)) & (
            (stuff_mask_sums[k_st] / w_total_stuff) >= float(mask_thresh)
        )
        s_valid_packed[st_th] = (np.packbits(s_valid.ravel()), bool(np.any(s_valid)))
    del stuff_weighted_sum, stuff_mask_sums

    cands.sort(key=lambda x: x[0], reverse=True)
    used = [False] * len(cands)
    cands_bin = [c[5] >= mask_thresh for c in cands]
    cands_area = [float(np.count_nonzero(b)) for b in cands_bin]
    cat_indices: dict[int, list[int]] = defaultdict(list)
    for k, cand in enumerate(cands):
        cat_indices[cand[3]].append(k)

    fused_things: list[tuple[int, float, int, int, int, int, np.ndarray, float]] = []
    for i, (_, wi, vi, ci, si, mi) in enumerate(cands):
        if used[i]:
            continue
        used[i] = True
        bi = cands_bin[i]
        area_i = cands_area[i]
        if area_i <= 0.0:
            continue
        best_per_view: dict[str, tuple[float, int]] = {}
        for j in cat_indices.get(ci, ()):
            if j <= i or used[j]:
                continue
            vj = cands[j][2]
            if vj == vi:
                continue
            inter = float(np.count_nonzero(bi & cands_bin[j]))
            if inter <= 0.0:
                continue
            union = area_i + cands_area[j] - inter
            if union <= 0.0:
                continue
            iou = inter / union
            if iou > cluster_iou:
                prev = best_per_view.get(vj)
                if prev is None or iou > prev[0]:
                    best_per_view[vj] = (iou, j)
        members = [i] + [idx_j for _, idx_j in best_per_view.values()]
        for idx_j in members:
            used[idx_j] = True
        w_agree = sum(cands[m][1] for m in members)
        ws_sum = sum(cands[m][1] * cands[m][4] for m in members)
        mean_s = ws_sum / max(1e-6, w_agree)
        support = min(1.0, w_agree / max(1e-6, w_total_things))
        cons_s = (
            mean_s * (float(single_view_penalty) + (1.0 - float(single_view_penalty)) * support)
            if n_views > 1
            else mean_s
        )
        if cons_s < float(min_grid_th):
            continue
        if len(members) == 1:
            fused_mask = cands[members[0]][5]
        else:
            fused_mask = np.zeros((hm_c, wm_c), dtype=np.float32)
            for m in members:
                fused_mask += (cands[m][1] * cands[m][4]) * cands[m][5]
            fused_mask /= max(1e-6, ws_sum)
        orig_a = float(np.count_nonzero(fused_mask >= mask_thresh))
        if orig_a > 0.0:
            nz = np.argwhere(fused_mask >= (1.0 / 254.0))
            if len(nz) > 0:
                y0, x0 = int(nz[:, 0].min()), int(nz[:, 1].min())
                y1, x1 = int(nz[:, 0].max()) + 1, int(nz[:, 1].max()) + 1
                # Scale by 254.0 so mask_thresh=0.50 hits uint8 >= 127 exact (127/254 == 0.5)
                crop_u8 = np.clip(np.rint(fused_mask[y0:y1, x0:x1] * 254.0), 0, 254).astype(np.uint8)
                fused_things.append((ci, float(cons_s), y0, y1, x0, x1, crop_u8, orig_a))

    return (hm_c, wm_c, orig_h, orig_w, w_total_stuff, stuff_weighted_avg, s_valid_packed, fused_things)


def _eval_prepared_image_stats(
    prep: tuple[Any, ...] | None,
    gt_small: np.ndarray,
    gt_cat_small: dict[int, int],
    th: dict[int, float],
    mask_thresh: float = 0.50,
    overlap_thresh: float = 0.50,
    min_area_by_cat: dict[int, int] = DEFAULT_MIN_AREAS,
    min_things_floor: int = 0,
    floor_scale: float = 0.78,
    floor_min_th: float = 0.40,
    floor_max_things: int = 12,
) -> dict[int, tuple[int, int, int, float]]:
    """Evaluate per-class (tp, fp, fn, iou_sum) on one compact pre-clustered image at proposal resolution."""
    if prep is None:
        return _match_panoptic_maps(gt_small, gt_cat_small, np.zeros_like(gt_small), {})
    hm_c, wm_c, orig_h, orig_w, _w_total, stuff_weighted_avg_h, s_valid_packed, fused_things = prep
    stuff_thresh = float(th.get(1, 0.45))
    stuff_key = min(s_valid_packed.keys(), key=lambda k: abs(k - stuff_thresh))
    packed_mask, has_stuff_cand = s_valid_packed[stuff_key]
    active_things = [t for t in fused_things if t[1] >= float(th.get(t[0], 0.50))]
    if min_things_floor > 0 and len(active_things) < int(min_things_floor):
        extras = [
            t
            for t in fused_things
            if t[1] < float(th.get(t[0], 0.50))
            and t[1] >= max(float(floor_min_th), float(th.get(t[0], 0.50)) * float(floor_scale))
        ]
        if extras:
            extras.sort(key=lambda t: t[1], reverse=True)
            need = max(0, int(floor_max_things) - len(active_things))
            if need > 0:
                active_things = active_things + extras[:need]
                active_things.sort(key=lambda t: t[1], reverse=True)
    if not has_stuff_cand and not active_things:
        return _match_panoptic_maps(gt_small, gt_cat_small, np.zeros_like(gt_small), {})

    meta_slots: list[tuple[int, float]] = []
    best_weight = np.full((hm_c, wm_c), -1.0, dtype=np.float32)
    raw_pan = np.zeros((hm_c, wm_c), dtype=np.int32)
    best_valid = np.zeros((hm_c, wm_c), dtype=bool)
    if has_stuff_cand:
        meta_slots.append((1, 0.0))
        best_weight = stuff_weighted_avg_h.astype(np.float32)
        raw_pan.fill(1)
        best_valid = np.unpackbits(packed_mask)[: hm_c * wm_c].reshape(hm_c, wm_c).astype(bool)

    th_u8 = max(1, min(254, int(np.ceil(float(mask_thresh) * 254.0 - 1e-9))))
    inv_254 = np.float32(1.0 / 254.0)
    for ci, cons_s, y0, y1, x0, x1, crop_u8, orig_a in active_things:
        fmask = crop_u8.astype(np.float32) * inv_254
        w_layer = np.float32(cons_s) * fmask
        slot_num = len(meta_slots) + 1
        meta_slots.append((ci, orig_a))
        bw_sub = best_weight[y0:y1, x0:x1]
        better = w_layer > bw_sub
        if np.any(better):
            bw_sub[better] = w_layer[better]
            rp_sub = raw_pan[y0:y1, x0:x1]
            rp_sub[better] = slot_num
            bv_sub = best_valid[y0:y1, x0:x1]
            bv_sub[better] = (crop_u8 >= th_u8)[better]
    raw_pan[~best_valid] = 0
    surv_counts = np.bincount(raw_pan.ravel(), minlength=len(meta_slots) + 1)

    scale_area = float(orig_h * orig_w) / float(max(1, hm_c * wm_c))
    small_pan = np.zeros((hm_c, wm_c), dtype=np.int32)
    seg_cat: dict[int, int] = {}
    nid = 1
    for slot_idx, (cid, orig_a) in enumerate(meta_slots):
        sa = float(surv_counts[slot_idx + 1])
        if sa <= 0.0:
            continue
        if cid not in cfg.STUFF_CLASSES and (sa / orig_a) < overlap_thresh:
            continue
        if (sa * scale_area) < float(min_area_by_cat.get(cid, 0)):
            continue
        small_pan[raw_pan == (slot_idx + 1)] = nid
        seg_cat[nid] = cid
        nid += 1
    return _match_panoptic_maps(gt_small, gt_cat_small, small_pan, seg_cat)


def tune_thresholds_nested_cv(
    entries_by_id: dict[str, tuple[tuple[int, int], list[tuple[float, str, np.ndarray, np.ndarray]]]] | None,
    gt_maps: dict[str, tuple[np.ndarray, dict[int, int]]],
    base_thresholds: dict[int, float] | None = None,
    single_view_penalty: float = 0.72,
    reg_lambda: float = 0.06,
    n_inner_folds: int = 5,
    entry_loader: Callable[[str], tuple[tuple[int, int], list[tuple[float, str, np.ndarray, np.ndarray]]]] | None = None,
    min_things_floor: int = 0,
    max_thing_thresh: float = 0.70,
) -> tuple[dict[int, float], dict[str, Any], float]:
    """Fast O(1)-proposal-RAM 5-fold nested inner-CV threshold tuning preventing 61-image OOM & over-pruning."""
    if entries_by_id is None and entry_loader is None:
        raise ValueError("Must provide either entries_by_id or entry_loader!")
    prior = dict(base_thresholds if base_thresholds is not None else CONSERVATIVE_THRESHOLDS)
    img_ids = sorted(entries_by_id.keys()) if entries_by_id is not None else sorted(gt_maps.keys())
    if len(img_ids) < n_inner_folds:
        n_inner_folds = max(1, len(img_ids))

    inner_folds: list[list[str]] = [img_ids[i::n_inner_folds] for i in range(n_inner_folds)]
    grid = [x for x in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70) if x <= float(max_thing_thresh) + 1e-6]
    min_grid_th = float(min(grid))
    cand_stuff_ths = tuple(sorted({round(float(x), 4) for x in (grid + [prior.get(1, 0.45)])}))

    prep_map: dict[str, tuple[Any, ...] | None] = {}
    small_gt_map: dict[str, tuple[np.ndarray, dict[int, int]]] = {}
    for iid in img_ids:
        (oh, ow), views = entries_by_id[iid] if entries_by_id is not None else entry_loader(iid)  # type: ignore[misc]
        prep = _prepare_image_clusters_for_tuning(
            views,
            oh,
            ow,
            single_view_penalty=single_view_penalty,
            min_grid_th=min_grid_th,
            candidate_stuff_ths=cand_stuff_ths,
        )
        del views
        prep_map[iid] = prep
        gp, gc_m = gt_maps[iid]
        if prep is None or (gp.shape[0], gp.shape[1]) == (prep[0], prep[1]):
            small_gt_map[iid] = (gp, gc_m)
        else:
            hm_c, wm_c = prep[0], prep[1]
            yi = (np.arange(hm_c, dtype=np.int64) * gp.shape[0]) // hm_c
            xi = (np.arange(wm_c, dtype=np.int64) * gp.shape[1]) // wm_c
            sgp = gp[np.ix_(yi, xi)]
            pres = set(np.unique(sgp).tolist()) - {0}
            small_gt_map[iid] = (sgp, {k: v for k, v in gc_m.items() if k in pres})

    stat_cache: dict[tuple[str, tuple[tuple[int, float], ...]], dict[int, tuple[int, int, int, float]]] = {}

    def _eval_pq_cached(sub_ids: list[str], th: dict[int, float]) -> float:
        th_key = tuple((c, float(th[c])) for c in cfg.ALL_CLASSES)
        tot_tp: dict[int, int] = defaultdict(int)
        tot_fp: dict[int, int] = defaultdict(int)
        tot_fn: dict[int, int] = defaultdict(int)
        tot_iou: dict[int, float] = defaultdict(float)
        for iid in sub_ids:
            ck = (iid, th_key)
            st = stat_cache.get(ck)
            if st is None:
                sgp, sgc = small_gt_map[iid]
                st = _eval_prepared_image_stats(
                    prep_map[iid], sgp, sgc, th, min_things_floor=min_things_floor
                )
                stat_cache[ck] = st
            for c, (tp, fp, fn, iou_s) in st.items():
                tot_tp[c] += tp
                tot_fp[c] += fp
                tot_fn[c] += fn
                tot_iou[c] += iou_s
        cats = sorted(set(tot_tp) | set(tot_fp) | set(tot_fn))
        if not cats:
            return 1.0
        return float(np.mean([tot_iou[c] / (tot_tp[c] + 0.5 * tot_fp[c] + 0.5 * tot_fn[c]) for c in cats]))

    def _fit_inner(train_ids: list[str]) -> dict[int, float]:
        cur_th = dict(prior)
        best_obj = _eval_pq_cached(train_ids, cur_th)
        for cid in cfg.ALL_CLASSES:
            best_c = cur_th[cid]
            for cand in grid:
                trial = dict(cur_th)
                trial[cid] = float(cand)
                pq_val = _eval_pq_cached(train_ids, trial)
                reg = reg_lambda * sum((trial[k] - prior[k]) ** 2 for k in cfg.ALL_CLASSES)
                obj = pq_val - reg
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    best_c = float(cand)
            cur_th[cid] = best_c
        return cur_th

    oof_th_by_id: dict[str, dict[int, float]] = {}
    chosen_ths: list[dict[int, float]] = []
    if n_inner_folds > 1:
        for k in range(n_inner_folds):
            val_ids = inner_folds[k]
            tr_ids = [iid for j, grp in enumerate(inner_folds) if j != k for iid in grp]
            th_k = _fit_inner(tr_ids)
            chosen_ths.append(th_k)
            for iid in val_ids:
                oof_th_by_id[iid] = th_k
        final_th = {
            cid: round(float(np.median([t[cid] for t in chosen_ths])), 3) for cid in cfg.ALL_CLASSES
        }
    else:
        final_th = _fit_inner(img_ids)
        for iid in img_ids:
            oof_th_by_id[iid] = final_th

    del prep_map, small_gt_map, stat_cache

    def _stream_eval_pq(th_map: dict[str, dict[int, float]]) -> dict[str, Any]:
        tot_tp: dict[int, int] = defaultdict(int)
        tot_fp: dict[int, int] = defaultdict(int)
        tot_fn: dict[int, int] = defaultdict(int)
        tot_iou: dict[int, float] = defaultdict(float)
        per_image_pqs: list[float] = []
        for iid in img_ids:
            (oh, ow), views = entries_by_id[iid] if entries_by_id is not None else entry_loader(iid)  # type: ignore[misc]
            pred_pan, pred_cat = fuse_multi_view_proposals(
                views,
                oh,
                ow,
                score_thresh_by_cat=th_map[iid],
                single_view_penalty=single_view_penalty,
                min_things_floor=min_things_floor,
            )
            gt_pan, gt_cat = gt_maps[iid]
            stats = _match_panoptic_maps(gt_pan, gt_cat, pred_pan, pred_cat)
            del views, pred_pan, pred_cat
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

    nested_res = _stream_eval_pq(oof_th_by_id)
    nested_pq = float(nested_res["dataset_pq"])
    in_sample_res = _stream_eval_pq({iid: final_th for iid in img_ids})
    return final_th, in_sample_res, nested_pq


def load_image_proposals_from_npz(
    npz_path: Path,
    model_weight: float,
    model_tag: str,
) -> tuple[tuple[int, int], list[tuple[float, str, np.ndarray, np.ndarray]]]:
    """Load saved per-view proposals for 1 image from compact .npz (honoring per-view weights if saved)."""
    with np.load(npz_path, allow_pickle=False) as d:
        oh = int(d["orig_h"])
        ow = int(d["orig_w"])
        n_views = int(d["n_views"])
        vnames = [str(d[f"view_{vi}_name"]) for vi in range(n_views)]
        has_weights = n_views > 0 and all(f"view_{vi}_weight" in d for vi in range(n_views))
        if has_weights:
            raw_ws = [max(1e-6, float(d[f"view_{vi}_weight"])) for vi in range(n_views)]
            pan_sum = sum(raw_ws[i] for i in range(n_views) if not vnames[i].startswith("stuff_only:"))
            denom = pan_sum if pan_sum > 0.0 else sum(raw_ws)
            norm_ws = [float(model_weight) * (w / denom) for w in raw_ws]
        else:
            pan_cnt = sum(1 for vn in vnames if not vn.startswith("stuff_only:"))
            denom_cnt = pan_cnt if pan_cnt > 0 else max(1, n_views)
            w_per_view = float(model_weight) / float(denom_cnt)
            norm_ws = [w_per_view for _ in range(n_views)]

        entries: list[tuple[float, str, np.ndarray, np.ndarray]] = []
        for vi in range(n_views):
            vname = vnames[vi]
            cls_l = d[f"view_{vi}_cls"].astype(np.float32)
            mp = d[f"view_{vi}_masks"]  # Keep float16 in memory to halve proposal RAM
            entries.append((norm_ws[vi], f"{model_tag}:{vname}", cls_l, mp))
    return (oh, ow), entries


def save_image_proposals_to_npz(
    out_path: Path,
    orig_h: int,
    orig_w: int,
    views: list[tuple[Any, ...]],
) -> None:
    """Atomically save compact per-view proposals for 1 image to .npz (3-tuples or weighted 4-tuples)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "orig_h": np.int32(orig_h),
        "orig_w": np.int32(orig_w),
        "n_views": np.int32(len(views)),
    }
    for vi, item in enumerate(views):
        if len(item) == 4:
            w_v, vname, cls_l, mp = item
            payload[f"view_{vi}_weight"] = np.float32(w_v)
        else:
            vname, cls_l, mp = item
        payload[f"view_{vi}_name"] = np.asarray(str(vname))
        payload[f"view_{vi}_cls"] = cls_l.astype(np.float32)
        payload[f"view_{vi}_masks"] = mp.astype(np.float16)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_path)


def _parse_weighted_dirs(spec: str) -> list[tuple[Path, float, str]]:
    """Parse 'dir1:1.0,dir2:0.8' into [(Path, weight, tag)]."""
    if not spec.strip():
        return []
    out: list[tuple[Path, float, str]] = []
    for idx, item in enumerate(spec.split(",")):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            p_str, w_str = item.rsplit(":", 1)
            try:
                w = float(w_str)
            except ValueError:
                p_str, w = item, 1.0
        else:
            p_str, w = item, 1.0
        p = Path(p_str)
        out.append((p, w, f"m{idx}_{p.name}"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Model Panoptic Proposal Ensemble & Consensus Validator")
    parser.add_argument("--oof-dirs", type=str, default="", help="Comma-separated OOF proposal dirs with optional :weight")
    parser.add_argument("--test-dirs", type=str, default="", help="Comma-separated test proposal dirs with optional :weight")
    parser.add_argument("--fold", type=int, default=0, help="Shared validation fold for OOF eval")
    parser.add_argument("--val-version", type=str, default="v2", choices=["v1", "v2", "v3"])
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--single-view-penalty", type=float, default=0.72)
    parser.add_argument("--min-things-floor", type=int, default=5, help="Per-image adaptive recall floor for blurred/hard scenes")
    parser.add_argument("--max-thing-thresh", type=float, default=0.70, help="Upper cap on Thing threshold during Nested-CV")
    parser.add_argument("--tune-thresholds", action="store_true")
    parser.add_argument("--thresholds-json", type=str, default="")
    parser.add_argument("--out-metrics", type=str, default=str(cfg.OOF_DIR / "oof_ensemble_metrics.json"))
    parser.add_argument("--out-sub", type=str, default=str(cfg.PREDS_DIR / "sub_v03_ensemble.csv"))
    parser.add_argument("--out-agreement-csv", type=str, default="")
    args = parser.parse_args()

    seed_everything(cfg.SEED)
    thresh_by_cat = dict(CONSERVATIVE_THRESHOLDS)
    if args.thresholds_json and Path(args.thresholds_json).is_file():
        with open(args.thresholds_json, "r") as f:
            td = json.load(f)
        raw_t = td.get("thresholds", td)
        thresh_by_cat = {int(k): float(v) for k, v in raw_t.items()}

    oof_specs = _parse_weighted_dirs(args.oof_dirs)
    oof_report: dict[str, Any] = {}
    if oof_specs:
        folds_df = pd.read_parquet(cfg.FOLDS_PATH)
        val_df = folds_df[folds_df["fold"] == args.fold].reset_index(drop=True)
        cache_paths = build_or_load_panoptic_cache(val_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)

        # Support subdirs "val_clean" & "val_corrupted" inside each oof_dir (or direct dir = val_corrupted)
        def _resolve_track_dir(base: Path, track: str) -> Path | None:
            sub = base / track
            if sub.is_dir():
                return sub
            return base if (track == "val_corrupted" and base.is_dir()) else None

        # Evaluate Corrupted & Clean tracks
        val_ids = val_df["image_id"].tolist()
        corr_gt_maps: dict[str, tuple[np.ndarray, dict[int, int]]] = {}
        if args.val_version == "v3":
            recipes_v3 = build_val_v3_recipes(val_ids, seed=cfg.SEED + 4046 + args.fold)
            for idx, row in val_df.iterrows():
                iid = str(row["image_id"])
                rgb_c, pan_c, sid_cat = load_cached_sample(cache_paths[iid])
                rcp_json, partner_ids = recipes_v3[iid]
                p_samples = [load_cached_sample(cache_paths[pid]) for pid in partner_ids]
                _, corr_pan, corr_cat = apply_val_corruption_v3(
                    rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_samples=p_samples
                )
                corr_gt_maps[iid] = (corr_pan.astype(np.int16, copy=False) if int(corr_pan.max()) < 32000 else corr_pan, corr_cat)
        elif args.val_version == "v2":
            recipes_v2 = build_val_v2_recipes(val_ids, seed=cfg.SEED + 2026 + args.fold)
            for idx, row in val_df.iterrows():
                iid = str(row["image_id"])
                rgb_c, pan_c, sid_cat = load_cached_sample(cache_paths[iid])
                rcp_json, partner_id = recipes_v2[iid]
                partner_sample = load_cached_sample(cache_paths[partner_id]) if partner_id else None
                _, corr_pan, corr_cat = apply_val_corruption_v2(
                    rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_sample=partner_sample
                )
                corr_gt_maps[iid] = (corr_pan.astype(np.int16, copy=False) if int(corr_pan.max()) < 32000 else corr_pan, corr_cat)
        else:
            for idx, row in val_df.iterrows():
                iid = str(row["image_id"])
                rgb_c, pan_c, sid_cat = load_cached_sample(cache_paths[iid])
                _, corr_pan = apply_val_corruption(
                    rgb_c, pan_c, str(row["val_corruption_recipe"]), seed=cfg.SEED + int(idx)
                )
                assert corr_pan is not None
                corr_gt_maps[iid] = (corr_pan.astype(np.int16, copy=False) if int(corr_pan.max()) < 32000 else corr_pan, sid_cat)

        # Stream single-model Corrupted OOF scores 1 image at a time (O(1) proposal RAM)
        resolved_corr_dirs: list[tuple[Path, float, str]] = []
        per_model_corr_pq: dict[str, float] = {}
        for dpath, wt, tag in oof_specs:
            tdir = _resolve_track_dir(dpath, "val_corrupted")
            assert tdir is not None, f"Missing val_corrupted proposals in {dpath}"
            resolved_corr_dirs.append((tdir, wt, tag))
            s_tp, s_fp, s_fn, s_iou = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(float)
            s_ipqs: list[float] = []
            for iid in val_ids:
                (oh, ow), views = load_image_proposals_from_npz(tdir / f"{iid}.npz", wt, tag)
                pp, pc = fuse_multi_view_proposals(
                    views,
                    oh,
                    ow,
                    score_thresh_by_cat=thresh_by_cat,
                    single_view_penalty=args.single_view_penalty,
                    min_things_floor=args.min_things_floor,
                )
                gp, gc_m = corr_gt_maps[iid]
                stats = _match_panoptic_maps(gp, gc_m, pp, pc)
                del views, pp, pc
                if not stats:
                    s_ipqs.append(1.0)
                    continue
                img_p = []
                for c, (tp, fp, fn, iou_s) in stats.items():
                    s_tp[c] += tp
                    s_fp[c] += fp
                    s_fn[c] += fn
                    s_iou[c] += iou_s
                    den = tp + 0.5 * fp + 0.5 * fn
                    img_p.append(iou_s / den if den > 0 else 0.0)
                s_ipqs.append(float(np.mean(img_p)))
            sres = finalize_pq_report(s_tp, s_fp, s_fn, s_iou, s_ipqs, len(val_ids))
            per_model_corr_pq[tag] = float(sres["dataset_pq"])
            print(f"  Single Model [{tag}] Corr-{args.val_version} PQ = {per_model_corr_pq[tag]:.5f}", flush=True)

        def _load_ens_oof_entry(iid: str) -> tuple[tuple[int, int], list[tuple[float, str, np.ndarray, np.ndarray]]]:
            merged: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            oh_m, ow_m = 0, 0
            for tdir, wt, tag in resolved_corr_dirs:
                (oh_m, ow_m), vs = load_image_proposals_from_npz(tdir / f"{iid}.npz", wt, tag)
                merged.extend(vs)
            return (oh_m, ow_m), merged

        nested_pq = None
        if args.tune_thresholds:
            thresh_by_cat, corr_res, nested_pq = tune_thresholds_nested_cv(
                None,
                corr_gt_maps,
                base_thresholds=thresh_by_cat,
                single_view_penalty=args.single_view_penalty,
                entry_loader=_load_ens_oof_entry,
                min_things_floor=args.min_things_floor,
                max_thing_thresh=args.max_thing_thresh,
            )
            print(f"  Nested-CV Tuned Ensemble Thresholds: {thresh_by_cat} | Nested OOF PQ={nested_pq:.5f}", flush=True)
        else:
            e_tp, e_fp, e_fn, e_iou = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(float)
            e_ipqs: list[float] = []
            for iid in val_ids:
                (oh, ow), views = _load_ens_oof_entry(iid)
                pp, pc = fuse_multi_view_proposals(
                    views,
                    oh,
                    ow,
                    score_thresh_by_cat=thresh_by_cat,
                    single_view_penalty=args.single_view_penalty,
                    min_things_floor=args.min_things_floor,
                )
                gp, gc_m = corr_gt_maps[iid]
                stats = _match_panoptic_maps(gp, gc_m, pp, pc)
                del views, pp, pc
                if not stats:
                    e_ipqs.append(1.0)
                    continue
                img_p = []
                for c, (tp, fp, fn, iou_s) in stats.items():
                    e_tp[c] += tp
                    e_fp[c] += fp
                    e_fn[c] += fn
                    e_iou[c] += iou_s
                    den = tp + 0.5 * fp + 0.5 * fn
                    img_p.append(iou_s / den if den > 0 else 0.0)
                e_ipqs.append(float(np.mean(img_p)))
            corr_res = finalize_pq_report(e_tp, e_fp, e_fn, e_iou, e_ipqs, len(val_ids))

        del corr_gt_maps
        gc.collect()

        # Check if clean OOF proposals exist across ALL oof_specs
        clean_dirs = [_resolve_track_dir(dpath, "val_clean") for dpath, _, _ in oof_specs]
        clean_res: dict[str, Any] | None = None
        per_model_clean_pq: dict[str, float] = {}
        if all(cd is not None and (cd / f"{val_ids[0]}.npz").is_file() for cd in clean_dirs):
            ann_lookup: dict[str, list[dict[str, Any]]] = {}
            val_id_set = set(val_ids)
            with open(cfg.TRAIN_ANN_PATH, "r") as f:
                for r in csv.DictReader(f):
                    if r[cfg.ID_COL] in val_id_set:
                        ann_lookup[r[cfg.ID_COL]] = json.loads(r[cfg.TARGET_COL])
            clean_sizes = {
                str(row["image_id"]): (int(row["height"]), int(row["width"]))
                for _, row in val_df.iterrows()
            }
            ens_clean_segs: dict[str, list[dict[str, Any]]] = {}
            single_clean_segs: dict[str, dict[str, list[dict[str, Any]]]] = {tag: {} for _, _, tag in oof_specs}
            for iid in val_ids:
                all_views: list[tuple[float, str, np.ndarray, np.ndarray]] = []
                oh, ow = clean_sizes[iid]
                for (dpath, wt, tag), cd in zip(oof_specs, clean_dirs):
                    assert cd is not None
                    (oh, ow), views = load_image_proposals_from_npz(cd / f"{iid}.npz", wt, tag)
                    sp, sc = fuse_multi_view_proposals(
                        views, oh, ow, score_thresh_by_cat=thresh_by_cat, single_view_penalty=args.single_view_penalty
                    )
                    single_clean_segs[tag][iid] = panoptic_map_to_segments(sp, sc)
                    all_views.extend(views)
                ep, ec = fuse_multi_view_proposals(
                    all_views, oh, ow, score_thresh_by_cat=thresh_by_cat, single_view_penalty=args.single_view_penalty
                )
                ens_clean_segs[iid] = panoptic_map_to_segments(ep, ec)
            for tag, s_segs in single_clean_segs.items():
                sc_res = compute_panoptic_quality(ann_lookup, s_segs, clean_sizes)
                per_model_clean_pq[tag] = float(sc_res["dataset_pq"])
                print(f"  Single Model [{tag}] Clean PQ = {per_model_clean_pq[tag]:.5f}", flush=True)
            clean_res = compute_panoptic_quality(ann_lookup, ens_clean_segs, clean_sizes)

        corr_pq = float(corr_res["dataset_pq"])
        clean_pq = float(clean_res["dataset_pq"]) if clean_res is not None else 0.0
        combined_pq = (0.7 * corr_pq + 0.3 * clean_pq) if clean_res is not None else corr_pq
        oof_report = {
            "fold": args.fold,
            "val_version": args.val_version,
            "models": [{"dir": str(d), "weight": wt, "tag": tag} for d, wt, tag in oof_specs],
            "single_view_penalty": float(args.single_view_penalty),
            "thresholds": thresh_by_cat,
            "nested_corr_pq": nested_pq,
            "per_model_corr_pq": per_model_corr_pq,
            "per_model_clean_pq": per_model_clean_pq,
            "val_corrupted": corr_res,
            "val_clean": clean_res,
            "combined_pq": combined_pq,
        }
        safe_write_text(json.dumps(oof_report, indent=2), args.out_metrics)
        print(
            f"[Ensemble OOF Fold {args.fold}] Corr-{args.val_version} PQ={corr_pq:.5f}"
            + (f" | Clean PQ={clean_pq:.5f} | Combined={combined_pq:.5f}" if clean_res else ""),
            flush=True,
        )

    test_specs = _parse_weighted_dirs(args.test_dirs)
    if test_specs:
        sample_df = pd.read_csv(cfg.SAMPLE_SUB_PATH)
        test_sizes: dict[str, tuple[int, int]] = {}
        sub_rows: list[dict[str, str]] = []
        agree_rows: list[dict[str, Any]] = []

        for idx, iid in enumerate(sample_df[cfg.ID_COL].tolist()):
            all_views: list[tuple[float, str, np.ndarray, np.ndarray]] = []
            oh, ow = 0, 0
            for dpath, wt, tag in test_specs:
                npz_p = dpath / f"{iid}.npz"
                assert npz_p.is_file(), f"Missing test proposal {npz_p}"
                (moh, mow), views = load_image_proposals_from_npz(npz_p, wt, tag)
                oh, ow = moh, mow
                all_views.extend(views)
            test_sizes[iid] = (oh, ow)

            pred_pan, pred_cat, st = fuse_multi_view_proposals(
                all_views,
                oh,
                ow,
                score_thresh_by_cat=thresh_by_cat,
                single_view_penalty=args.single_view_penalty,
                return_stats=True,
                min_things_floor=args.min_things_floor,
            )
            segs = panoptic_map_to_segments(pred_pan, pred_cat)
            sub_rows.append({cfg.ID_COL: iid, cfg.TARGET_COL: json.dumps(segs, separators=(",", ":"))})
            st["image_id"] = iid
            agree_rows.append(st)
            if (idx + 1) % 50 == 0:
                gc.collect()
                print(f"  Ensemble test fused {idx + 1}/{len(sample_df)}...", flush=True)

        out_sub = Path(args.out_sub)
        safe_save_csv_df(pd.DataFrame(sub_rows), out_sub)
        val_stats = validate_submission_csv(out_sub, cfg.SAMPLE_SUB_PATH, test_sizes)
        print(f"Saved & validated Ensemble CSV {out_sub}: {json.dumps(val_stats)}", flush=True)

        if args.out_agreement_csv:
            ap = Path(args.out_agreement_csv)
            safe_save_csv_df(pd.DataFrame(agree_rows), ap)
            print(f"Saved test consensus agreement table -> {ap}", flush=True)


if __name__ == "__main__":
    main()
