"""Unified Pure-Vision Panoptic Inference, Conditional Restoration, Polarity Correction & Proposal Export."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
import csv
import gc
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from shared.utils import safe_save_csv_df, safe_write_text
from task_4.src.collage import detect_collage_2x2, infer_quadrants_composite_views
from task_4.src.corruptions import (
    apply_d4_transform,
    apply_val_corruption,
    apply_val_corruption_v2,
    apply_val_corruption_v3,
    build_val_v2_recipes,
    build_val_v3_recipes,
)
from task_4.src.dataset import (
    build_or_load_panoptic_cache,
    load_cached_sample,
    load_train_rgb_aligned,
    resolve_image_path,
)
from task_4.src.ensemble_panoptic import (
    CONSERVATIVE_THRESHOLDS,
    filter_queries_to_proposals,
    fuse_multi_view_proposals,
    load_image_proposals_from_npz,
    save_image_proposals_to_npz,
    tune_thresholds_nested_cv,
)
from task_4.src.metrics import (
    _match_panoptic_maps,
    compute_panoptic_quality,
    finalize_pq_report,
    panoptic_map_to_segments,
    validate_submission_csv,
)
from task_4.src.models import (
    load_panoptic_checkpoint,
    predict_raw_queries_unified,
    resolve_amp_dtype,
)
from task_4.src.orientation import (
    get_orientation_decision,
    get_restore_rotation_k,
    load_orientation_ensemble,
    rotate_proposals_back,
    score_panoptic_query_confidence,
)
from task_4.src.polarity import load_polarity_ensemble, predict_polarity_probs
from task_4.src.stuff_seg import load_stuff_checkpoint, predict_stuff_prob_map

csv.field_size_limit(sys.maxsize)


def collect_image_tta_views(
    model: torch.nn.Module,
    img_u8: np.ndarray,
    device: torch.device,
    infer_size: int = 1024,
    tta: str = "hflip",
    amp_dtype: torch.dtype | None = None,
    use_restore: bool = False,
    restore_mode: str | None = None,
    invert_flag: bool = False,
    restore_rot_k: int = 0,
    arch_type: str = "mask2former",
    fixed_image_size: int | None = None,
    prop_max_side: int | None = 512,
    min_prob: float = 0.20,
) -> list[tuple[float, str, np.ndarray, np.ndarray]]:
    """Run requested TTA schedule and return compact unflipped/unrotated proposals [(w, name, cls_f, mp_f)]."""
    work_img, _ = apply_d4_transform(img_u8, None, restore_rot_k) if restore_rot_k != 0 else (img_u8, None)

    if tta == "none":
        specs = [(1.0, "orig", int(infer_size), False)]
    elif tta == "hflip" or arch_type == "eomt":
        sz = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else int(infer_size)
        specs = [
            (0.5, "orig", sz, False),
            (0.5, "hflip", sz, True),
        ]
    else:  # ms_hflip
        hi = int(infer_size)
        lo = max(640, int(round((hi * 0.875) / 32.0)) * 32)
        if lo == hi:
            specs = [(0.5, f"s{hi}_orig", hi, False), (0.5, f"s{hi}_hflip", hi, True)]
        else:
            specs = [
                (0.30, f"s{hi}_orig", hi, False),
                (0.30, f"s{hi}_hflip", hi, True),
                (0.20, f"s{lo}_orig", lo, False),
                (0.20, f"s{lo}_hflip", lo, True),
            ]

    views: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    for w_v, vname, sz, do_flip in specs:
        inp = np.ascontiguousarray(np.fliplr(work_img)) if do_flip else work_img
        view_rmode = ("chroma_mild" if do_flip else "wb_dark") if restore_mode == "dual_tta" else restore_mode
        cls_l, mp = predict_raw_queries_unified(
            model,
            inp,
            device,
            infer_size=sz,
            amp_dtype=amp_dtype,
            use_restore=use_restore,
            restore_mode=view_rmode,
            invert_flag=invert_flag,
            arch_type=arch_type,
            fixed_image_size=fixed_image_size,
            out_max_side=prop_max_side,
        )
        if do_flip and mp.shape[0] > 0:
            mp = np.ascontiguousarray(mp[:, :, ::-1])
        if restore_rot_k != 0 and mp.shape[0] > 0:
            mp = rotate_proposals_back(cls_l, mp, restore_rot_k)
        cls_f, mp_f = filter_queries_to_proposals(cls_l, mp, min_prob=min_prob)
        views.append((float(w_v), vname, cls_f, mp_f))
        del cls_l, mp
    return views


def _infer_full_image_views(
    model: torch.nn.Module,
    img_u8: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
    eff_infer_size: int,
    amp_dtype: torch.dtype | None,
    arch_type: str,
    fixed_image_size: int | None,
    eff_restore_mode: str | None,
    polarity_models: list[torch.nn.Module],
    pol_sz: int,
    orientation_models: list[torch.nn.Module],
    ori_sz: int,
    stuff_model: torch.nn.Module | None,
    stuff_infer_size: int = 640,
) -> tuple[list[tuple[float, str, np.ndarray, np.ndarray]], bool, bool, bool]:
    """Run collage check -> polarity -> orientation(+tiebreaker) -> panoptic TTA -> optional Stuff specialist."""
    collage_used = False
    cinfo: dict[str, Any] = {}
    if args.collage_tiles:
        cinfo = detect_collage_2x2(img_u8)
        collage_used = bool(cinfo.get("is_collage", False))

    inv_flag = False
    k_res = 0
    rot_used = False
    views: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    keep_whole_w = float(getattr(args, "collage_keep_whole_weight", 0.0))

    if (not collage_used) or keep_whole_w > 0.0:
        if polarity_models:
            p_inv = predict_polarity_probs(img_u8, polarity_models, device, img_size=pol_sz)
            inv_flag = bool(p_inv >= float(args.polarity_thresh))

        if orientation_models:
            k_res, _conf, _pcls, tb_k = get_orientation_decision(
                img_u8,
                orientation_models,
                device,
                img_size=ori_sz,
                thresh=float(args.orientation_thresh),
                invert_flag=inv_flag,
            )
            if k_res == 0 and tb_k != 0 and not collage_used:
                # Pure-vision query-confidence tie-breaker for noisy/blurred rotated gray-zone scenes
                tb_sz = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else 640
                tb_rmode = "chroma_mild" if eff_restore_mode in ("dual_tta", "chroma_mild") else eff_restore_mode
                c0, _ = predict_raw_queries_unified(
                    model, img_u8, device, infer_size=tb_sz, amp_dtype=amp_dtype,
                    use_restore=args.use_restore, restore_mode=tb_rmode, invert_flag=inv_flag,
                    arch_type=arch_type, fixed_image_size=fixed_image_size, out_max_side=256,
                )
                rot_img, _ = apply_d4_transform(img_u8, None, tb_k)
                c1, _ = predict_raw_queries_unified(
                    model, rot_img, device, infer_size=tb_sz, amp_dtype=amp_dtype,
                    use_restore=args.use_restore, restore_mode=tb_rmode, invert_flag=inv_flag,
                    arch_type=arch_type, fixed_image_size=fixed_image_size, out_max_side=256,
                )
                if score_panoptic_query_confidence(c1) > score_panoptic_query_confidence(c0) + 0.03:
                    k_res = tb_k
                del c0, c1, rot_img
        rot_used = k_res != 0

        whole_views = collect_image_tta_views(
            model,
            img_u8,
            device,
            infer_size=eff_infer_size,
            tta=args.tta,
            amp_dtype=amp_dtype,
            use_restore=args.use_restore,
            restore_mode=eff_restore_mode,
            invert_flag=inv_flag,
            restore_rot_k=k_res,
            arch_type=arch_type,
            fixed_image_size=fixed_image_size,
            prop_max_side=args.prop_max_side,
            min_prob=0.20,
        )
        if collage_used and keep_whole_w > 0.0:
            for wv, vn, qc, qm in whole_views:
                views.append((wv * keep_whole_w, vn, qc, qm))
        else:
            views.extend(whole_views)

    if collage_used:
        q_views = infer_quadrants_composite_views(
            img_u8,
            yc=int(cinfo["yc"]),
            xc=int(cinfo["xc"]),
            model=model,
            device=device,
            infer_size=eff_infer_size,
            amp_dtype=amp_dtype,
            use_restore=args.use_restore,
            restore_mode=eff_restore_mode,
            arch_type=arch_type,
            fixed_image_size=fixed_image_size,
            polarity_models=polarity_models,
            polarity_img_size=pol_sz,
            polarity_thresh=args.polarity_thresh,
            orientation_models=orientation_models,
            orientation_img_size=ori_sz,
            orientation_thresh=args.orientation_thresh,
            use_hflip=(args.tta != "none"),
            multi_scale=(args.tta == "ms_hflip"),
            out_max_side=args.prop_max_side,
            min_prob=0.20,
        )
        q_total_w = float(args.collage_weight) if keep_whole_w > 0.0 else 1.0
        cw = q_total_w / float(max(1, len(q_views)))
        for vname, (qc, qm) in q_views.items():
            views.append((cw, vname, qc, qm))

    if stuff_model is not None and float(args.stuff_weight) > 0.0:
        s_rmode = "wb_dark" if (eff_restore_mode in (None, "none")) else str(eff_restore_mode)
        oh, ow = img_u8.shape[:2]
        if collage_used:
            # Also infer Stuff per restored quadrant and assemble composite Stuff prob map
            sc = min(1.0, float(args.prop_max_side) / float(max(1, max(oh, ow))))
            ch, cw_s = max(16, int(round(oh * sc))), max(16, int(round(ow * sc)))
            yc, xc = int(cinfo["yc"]), int(cinfo["xc"])
            cy = max(4, min(ch - 4, int(round(yc * ch / max(1, oh)))))
            cx = max(4, min(cw_s - 4, int(round(xc * cw_s / max(1, ow)))))
            s_comp = np.zeros((ch, cw_s), dtype=np.float16)
            quads = [(0, yc, 0, xc, 0, cy, 0, cx), (0, yc, xc, ow, 0, cy, cx, cw_s), (yc, oh, 0, xc, cy, ch, 0, cx), (yc, oh, xc, ow, cy, ch, cx, cw_s)]
            for y0, y1, x0, x1, cy0, cy1, cx0, cx1 in quads:
                q_img = np.ascontiguousarray(img_u8[y0:y1, x0:x1])
                inv_q = (predict_polarity_probs(q_img, polarity_models, device, img_size=pol_sz) >= float(args.polarity_thresh)) if polarity_models else False
                k_q = get_restore_rotation_k(q_img, orientation_models, device, img_size=ori_sz, thresh=float(args.orientation_thresh), invert_flag=inv_q)[0] if orientation_models else 0
                q_w, _ = apply_d4_transform(q_img, None, k_q) if k_q != 0 else (q_img, None)
                qm = predict_stuff_prob_map(
                    stuff_model, q_w, device, infer_size=stuff_infer_size, amp_dtype=amp_dtype,
                    use_hflip_tta=(args.tta != "none"), restore_mode=s_rmode, invert_flag=inv_q, out_max_side=max(cy1 - cy0, cx1 - cx0, 256),
                )
                if k_q != 0:
                    qm = rotate_proposals_back(np.empty((0,)), qm[None], k_q)[0]
                qm_rs = np.asarray(
                    Image.fromarray(np.clip(qm.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)).resize((cx1 - cx0, cy1 - cy0), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                s_comp[cy0:cy1, cx0:cx1] = qm_rs.astype(np.float16)
            sm = s_comp
        else:
            img_w, _ = apply_d4_transform(img_u8, None, k_res) if rot_used else (img_u8, None)
            sm = predict_stuff_prob_map(
                stuff_model,
                img_w,
                device,
                infer_size=stuff_infer_size,
                amp_dtype=amp_dtype,
                use_hflip_tta=(args.tta != "none"),
                restore_mode=s_rmode,
                invert_flag=inv_flag,
                out_max_side=args.prop_max_side,
            )
            if rot_used:
                sm = rotate_proposals_back(np.empty((0,)), sm[None], k_res)[0]
        s_logits = np.array([[6.0, -6.0, -6.0, -6.0, -6.0]], dtype=np.float32)
        views.append((float(args.stuff_weight), "stuff_only:segformer", s_logits, sm[None, :, :].astype(np.float16)))

    return views, inv_flag, rot_used, collage_used


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Panoptic Inference, Restoration, Tuning & Proposal Export")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--val-version", type=str, default="v3", choices=["v1", "v2", "v3"])
    parser.add_argument("--infer-size", type=int, default=1024)
    parser.add_argument("--tta", type=str, default="hflip", choices=["none", "hflip", "ms_hflip"])
    parser.add_argument("--use-restore", action="store_true")
    parser.add_argument(
        "--restore-mode",
        type=str,
        default="auto",
        choices=["auto", "none", "wb_dark", "chroma_mild", "dual_tta", "full"],
        help="wb_dark / chroma_mild / dual_tta fix tint, darkness & chroma noise with zero edge blur",
    )
    parser.add_argument("--polarity-dir", type=str, default="")
    parser.add_argument("--polarity-thresh", type=float, default=0.84)
    parser.add_argument("--orientation-dir", type=str, default="")
    parser.add_argument("--orientation-thresh", type=float, default=0.50)
    parser.add_argument("--collage-tiles", action="store_true", help="Detect 2x2 collages & run pure-quadrant TTA")
    parser.add_argument("--collage-weight", type=float, default=1.20)
    parser.add_argument("--collage-keep-whole-weight", type=float, default=0.0, help="0.0 = pure quadrant mode on collages")
    parser.add_argument("--stuff-ckpt", type=str, default="", help="Optional dedicated SegFormer Cat-1 Stuff checkpoint")
    parser.add_argument("--stuff-infer-size", type=int, default=640)
    parser.add_argument("--stuff-weight", type=float, default=0.50)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--tune-thresholds", action="store_true")
    parser.add_argument("--thresholds-json", type=str, default="")
    parser.add_argument("--single-view-penalty", type=float, default=0.65)
    parser.add_argument("--min-things-floor", type=int, default=5, help="Per-image adaptive recall floor for blurred scenes")
    parser.add_argument("--max-thing-thresh", type=float, default=0.70, help="Upper cap on Thing threshold during Nested-CV")
    parser.add_argument("--prop-max-side", type=int, default=512)
    parser.add_argument("--save-oof-props-dir", type=str, default="")
    parser.add_argument("--save-test-props-dir", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--out-sub", type=str, default=str(cfg.PREDS_DIR / "sub_v02_probe.csv"))
    parser.add_argument("--out-metrics", type=str, default=str(cfg.OOF_DIR / "oof_v02_metrics.json"))
    parser.add_argument("--skip-oof", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    seed_everything(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp, device)

    print(f"Loading checkpoint {args.checkpoint} on {device} (amp={amp_dtype})...", flush=True)
    model, ckpt_meta = load_panoptic_checkpoint(args.checkpoint, device)
    arch_type = str(ckpt_meta.get("arch_type", "mask2former"))
    fixed_image_size = ckpt_meta.get("fixed_image_size")
    eff_infer_size = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else int(args.infer_size)

    thresh_by_cat = dict(CONSERVATIVE_THRESHOLDS)
    if args.thresholds_json and Path(args.thresholds_json).is_file():
        with open(args.thresholds_json, "r") as tf:
            tdata = json.load(tf)
        raw_t = tdata.get("thresholds", tdata)
        thresh_by_cat = {int(k): float(v) for k, v in raw_t.items()}
        print(f"Loaded thresholds from {args.thresholds_json}: {thresh_by_cat}", flush=True)

    polarity_models, pol_sz = load_polarity_ensemble(args.polarity_dir, device)
    if polarity_models:
        print(f"Loaded {len(polarity_models)} pure-vision polarity detector folds (th={args.polarity_thresh:.2f}).", flush=True)
    orientation_models, ori_sz = load_orientation_ensemble(args.orientation_dir, device)
    if orientation_models:
        print(f"Loaded {len(orientation_models)} pure-vision 4-way orientation folds (th={args.orientation_thresh:.2f}).", flush=True)
    stuff_model = None
    if args.stuff_ckpt and Path(args.stuff_ckpt).is_file():
        stuff_model, _ = load_stuff_checkpoint(args.stuff_ckpt, device)
        print(f"Loaded dedicated Cat-1 Stuff specialist {args.stuff_ckpt} (w={args.stuff_weight:.2f}).", flush=True)
    eff_restore_mode = None if args.restore_mode == "auto" else str(args.restore_mode)

    oof_report: dict[str, Any] = {}
    if not args.skip_oof:
        folds_df = pd.read_parquet(cfg.FOLDS_PATH)
        val_df = folds_df[folds_df["fold"] == args.fold].reset_index(drop=True)
        cache_paths = build_or_load_panoptic_cache(val_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)
        val_ids = val_df["image_id"].tolist()

        corr_gt_maps: dict[str, tuple[np.ndarray, dict[int, int]]] = {}
        recipes_v2 = build_val_v2_recipes(val_ids, seed=cfg.SEED + 2026 + args.fold) if args.val_version == "v2" else {}
        recipes_v3 = build_val_v3_recipes(val_ids, seed=cfg.SEED + 4046 + args.fold) if args.val_version == "v3" else {}

        oof_corr_dir = Path(args.save_oof_props_dir) / "val_corrupted" if args.save_oof_props_dir else None
        oof_clean_dir = Path(args.save_oof_props_dir) / "val_clean" if args.save_oof_props_dir else None
        tune_tmp_dir: Path | None = None
        tune_prop_dir = oof_corr_dir
        if args.tune_thresholds and tune_prop_dir is None:
            tune_tmp_dir = Path(tempfile.mkdtemp(prefix="task4_tune_"))
            tune_prop_dir = tune_tmp_dir

        c_tp, c_fp, c_fn, c_iou = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(float)
        c_ipqs: list[float] = []
        n_pol_val_corr = 0
        n_rot_val_corr = 0
        try:
            for idx, row in val_df.iterrows():
                iid = str(row["image_id"])
                rgb_c, pan_c, sid_cat = load_cached_sample(cache_paths[iid])
                if args.val_version == "v3":
                    rcp_json, partner_ids = recipes_v3[iid]
                    p_samples = [load_cached_sample(cache_paths[pid]) for pid in partner_ids]
                    corr_img, corr_pan, corr_cat = apply_val_corruption_v3(
                        rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_samples=p_samples
                    )
                elif args.val_version == "v2":
                    rcp_json, partner_id = recipes_v2[iid]
                    partner_sample = load_cached_sample(cache_paths[partner_id]) if partner_id else None
                    corr_img, corr_pan, corr_cat = apply_val_corruption_v2(
                        rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_sample=partner_sample
                    )
                else:
                    corr_img, corr_pan = apply_val_corruption(
                        rgb_c, pan_c, str(row["val_corruption_recipe"]), seed=cfg.SEED + int(idx)
                    )
                    assert corr_pan is not None
                    corr_cat = sid_cat

                corr_gt_maps[iid] = (
                    corr_pan.astype(np.int16, copy=False) if int(corr_pan.max()) < 32000 else corr_pan,
                    corr_cat,
                )
                oh, ow = corr_img.shape[:2]

                views, inv_flag, rot_used, _col_u = _infer_full_image_views(
                    model,
                    corr_img,
                    device,
                    args,
                    eff_infer_size=eff_infer_size,
                    amp_dtype=amp_dtype,
                    arch_type=arch_type,
                    fixed_image_size=fixed_image_size,
                    eff_restore_mode=eff_restore_mode,
                    polarity_models=polarity_models,
                    pol_sz=pol_sz,
                    orientation_models=orientation_models,
                    ori_sz=ori_sz,
                    stuff_model=stuff_model,
                    stuff_infer_size=args.stuff_infer_size,
                )
                if inv_flag:
                    n_pol_val_corr += 1
                if rot_used:
                    n_rot_val_corr += 1
                if oof_corr_dir is not None:
                    save_image_proposals_to_npz(oof_corr_dir / f"{iid}.npz", oh, ow, views)
                if args.tune_thresholds and tune_tmp_dir is not None:
                    save_image_proposals_to_npz(tune_tmp_dir / f"{iid}.npz", oh, ow, views)

                if not args.tune_thresholds:
                    pp, pc = fuse_multi_view_proposals(
                        views,
                        oh,
                        ow,
                        score_thresh_by_cat=thresh_by_cat,
                        single_view_penalty=args.single_view_penalty,
                        min_things_floor=args.min_things_floor,
                    )
                    stats = _match_panoptic_maps(corr_gt_maps[iid][0], corr_gt_maps[iid][1], pp, pc)
                    del pp, pc
                    if not stats:
                        c_ipqs.append(1.0)
                    else:
                        img_p = []
                        for c, (tp, fp, fn, iou_s) in stats.items():
                            c_tp[c] += tp
                            c_fp[c] += fp
                            c_fn[c] += fn
                            c_iou[c] += iou_s
                            den = tp + 0.5 * fp + 0.5 * fn
                            img_p.append(iou_s / den if den > 0 else 0.0)
                        c_ipqs.append(float(np.mean(img_p)))
                del views, rgb_c, pan_c, corr_img
                if (idx + 1) % 20 == 0 or (idx + 1) == len(val_df):
                    gc.collect()
                    print(f"  Val-Corrupted ({args.val_version}) inferred {idx + 1}/{len(val_df)}...", flush=True)

            nested_pq = None
            if args.tune_thresholds:
                assert tune_prop_dir is not None
                thresh_by_cat, corr_res, nested_pq = tune_thresholds_nested_cv(
                    None,
                    corr_gt_maps,
                    base_thresholds=thresh_by_cat,
                    single_view_penalty=args.single_view_penalty,
                    entry_loader=lambda k: load_image_proposals_from_npz(tune_prop_dir / f"{k}.npz", 1.0, "v"),
                    min_things_floor=args.min_things_floor,
                    max_thing_thresh=args.max_thing_thresh,
                )
                print(
                    f"Nested-CV Tuned Thresholds (Fold {args.fold}): {thresh_by_cat} | Nested PQ={nested_pq:.5f}",
                    flush=True,
                )
            else:
                corr_res = finalize_pq_report(c_tp, c_fp, c_fn, c_iou, c_ipqs, len(val_ids))
        finally:
            if tune_tmp_dir is not None:
                shutil.rmtree(tune_tmp_dir, ignore_errors=True)

        del corr_gt_maps
        gc.collect()

        # Val-Clean full-resolution evaluation
        ann_lookup: dict[str, list[dict[str, Any]]] = {}
        val_id_set = set(val_ids)
        with open(cfg.TRAIN_ANN_PATH, "r") as f:
            for r in csv.DictReader(f):
                if r[cfg.ID_COL] in val_id_set:
                    ann_lookup[r[cfg.ID_COL]] = json.loads(r[cfg.TARGET_COL])

        clean_pred_by_id: dict[str, list[dict[str, Any]]] = {}
        clean_sizes: dict[str, tuple[int, int]] = {}
        n_pol_val_clean = 0
        n_rot_val_clean = 0
        for idx, row in val_df.iterrows():
            iid = str(row["image_id"])
            img_p = resolve_image_path(row["path"], cfg.TRAIN_IMAGES_DIR, image_id=iid)
            ori_val = int(row["exif_orientation"]) if "exif_orientation" in val_df.columns else None
            rgb_full = load_train_rgb_aligned(img_p, exif_orientation=ori_val)
            oh, ow = rgb_full.shape[:2]
            clean_sizes[iid] = (oh, ow)

            views, inv_flag, rot_used, _col_u = _infer_full_image_views(
                model,
                rgb_full,
                device,
                args,
                eff_infer_size=eff_infer_size,
                amp_dtype=amp_dtype,
                arch_type=arch_type,
                fixed_image_size=fixed_image_size,
                eff_restore_mode=eff_restore_mode,
                polarity_models=polarity_models,
                pol_sz=pol_sz,
                orientation_models=orientation_models,
                ori_sz=ori_sz,
                stuff_model=stuff_model,
                stuff_infer_size=args.stuff_infer_size,
            )
            if inv_flag:
                n_pol_val_clean += 1
            if rot_used:
                n_rot_val_clean += 1
            if oof_clean_dir is not None:
                save_image_proposals_to_npz(
                    oof_clean_dir / f"{iid}.npz",
                    oh,
                    ow,
                    views,
                )
            p_map, p_cat = fuse_multi_view_proposals(
                views,
                oh,
                ow,
                score_thresh_by_cat=thresh_by_cat,
                single_view_penalty=args.single_view_penalty,
                min_things_floor=args.min_things_floor,
            )
            clean_pred_by_id[iid] = panoptic_map_to_segments(p_map, p_cat)
            del rgb_full, p_map, views
            if (idx + 1) % 20 == 0 or (idx + 1) == len(val_df):
                gc.collect()
                print(f"  Val-Clean inferred {idx + 1}/{len(val_df)}...", flush=True)

        clean_res = compute_panoptic_quality(ann_lookup, clean_pred_by_id, clean_sizes)
        oof_report = {
            "fold": args.fold,
            "arch_type": arch_type,
            "val_version": args.val_version,
            "tta": args.tta,
            "infer_size": eff_infer_size,
            "use_restore": bool(args.use_restore),
            "restore_mode": eff_restore_mode or ("full" if args.use_restore else "none"),
            "polarity_triggers_val_corr": n_pol_val_corr,
            "polarity_triggers_val_clean": n_pol_val_clean,
            "orientation_triggers_val_corr": n_rot_val_corr,
            "orientation_triggers_val_clean": n_rot_val_clean,
            "thresholds": thresh_by_cat,
            "nested_corr_pq": nested_pq,
            "val_corrupted": corr_res,
            "val_clean": clean_res,
            "combined_pq": 0.7 * float(corr_res["dataset_pq"]) + 0.3 * float(clean_res["dataset_pq"]),
        }
        safe_write_text(json.dumps(oof_report, indent=2), args.out_metrics)
        print(
            f"[OOF Fold {args.fold}] Clean PQ={clean_res['dataset_pq']:.5f} | "
            f"Corr-{args.val_version} PQ={corr_res['dataset_pq']:.5f} | "
            f"Combined={oof_report['combined_pq']:.5f} | "
            f"Pol(c={n_pol_val_corr},cl={n_pol_val_clean}) Rot(c={n_rot_val_corr},cl={n_rot_val_clean})",
            flush=True,
        )

    if not args.skip_test:
        sample_df = pd.read_csv(cfg.SAMPLE_SUB_PATH)
        test_sizes: dict[str, tuple[int, int]] = {}
        sub_rows: list[dict[str, str]] = []
        test_prop_dir = Path(args.save_test_props_dir) if args.save_test_props_dir else None
        n_pol_test = 0
        n_rot_test = 0
        n_col_test = 0

        for idx, iid in enumerate(sample_df[cfg.ID_COL].tolist()):
            img_p = resolve_image_path(cfg.TEST_IMAGES_DIR / f"{iid}.png", cfg.TEST_IMAGES_DIR, image_id=iid)
            with Image.open(img_p) as im:
                rgb_test = np.asarray(im.convert("RGB"), dtype=np.uint8)
            oh, ow = rgb_test.shape[:2]
            test_sizes[iid] = (oh, ow)

            views, inv_flag, rot_used, col_used = _infer_full_image_views(
                model,
                rgb_test,
                device,
                args,
                eff_infer_size=eff_infer_size,
                amp_dtype=amp_dtype,
                arch_type=arch_type,
                fixed_image_size=fixed_image_size,
                eff_restore_mode=eff_restore_mode,
                polarity_models=polarity_models,
                pol_sz=pol_sz,
                orientation_models=orientation_models,
                ori_sz=ori_sz,
                stuff_model=stuff_model,
                stuff_infer_size=args.stuff_infer_size,
            )
            if inv_flag:
                n_pol_test += 1
            if rot_used:
                n_rot_test += 1
            if col_used:
                n_col_test += 1
            if test_prop_dir is not None:
                save_image_proposals_to_npz(
                    test_prop_dir / f"{iid}.npz",
                    oh,
                    ow,
                    views,
                )

            pred_pan, pred_cat = fuse_multi_view_proposals(
                views,
                oh,
                ow,
                score_thresh_by_cat=thresh_by_cat,
                single_view_penalty=args.single_view_penalty,
                min_things_floor=args.min_things_floor,
            )
            segs = panoptic_map_to_segments(pred_pan, pred_cat)
            sub_rows.append({cfg.ID_COL: iid, cfg.TARGET_COL: json.dumps(segs, separators=(",", ":"))})
            del rgb_test, pred_pan, views
            if (idx + 1) % 50 == 0:
                gc.collect()
                print(f"  Test inferred {idx + 1}/{len(sample_df)}...", flush=True)

        out_sub = Path(args.out_sub)
        safe_save_csv_df(pd.DataFrame(sub_rows), out_sub)
        val_stats = validate_submission_csv(out_sub, cfg.SAMPLE_SUB_PATH, test_sizes)
        print(
            f"Saved & validated submission {out_sub} "
            f"(polarity_inverted={n_pol_test}/401, rotated={n_rot_test}/401, collages={n_col_test}/401): {json.dumps(val_stats)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
