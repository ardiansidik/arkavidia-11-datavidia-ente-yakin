"""Unified Pure-Vision Panoptic Training Script (Memory-Safe Streaming Eval, Mask2Former & EoMT-DINOv2)."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import gc
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from shared.utils import safe_copy_file, safe_write_text, timer
from task_4.src.corruptions import (
    apply_val_corruption,
    apply_val_corruption_v2,
    apply_val_corruption_v3,
    build_val_v2_recipes,
    build_val_v3_recipes,
)
from task_4.src.dataset import (
    Task4PanopticDataset,
    build_or_load_panoptic_cache,
    collate_panoptic_batch,
    load_cached_sample,
    load_pseudo_cache_dir,
    load_train_rgb_aligned,
    resolve_image_path,
)
from task_4.src.ensemble_panoptic import (
    CONSERVATIVE_THRESHOLDS,
    filter_queries_to_proposals,
    fuse_multi_view_proposals,
)
from task_4.src.metrics import _match_panoptic_maps, segments_to_panoptic_map
from task_4.src.models import (
    build_pure_vision_panoptic_model,
    get_differential_param_groups,
    load_panoptic_checkpoint,
    predict_raw_queries_unified,
    resolve_amp_dtype,
)
from task_4.src.polarity import load_polarity_ensemble, predict_polarity_probs

csv.field_size_limit(sys.maxsize)


class StreamingPQAccumulator:
    """Exact low-memory Panoptic Quality accumulator matching compute_panoptic_quality_from_maps bit-for-bit."""

    def __init__(self) -> None:
        self.tot_tp: dict[int, int] = defaultdict(int)
        self.tot_fp: dict[int, int] = defaultdict(int)
        self.tot_fn: dict[int, int] = defaultdict(int)
        self.tot_iou: dict[int, float] = defaultdict(float)
        self.per_image_pqs: list[float] = []
        self.n_images: int = 0

    def update(
        self,
        gt_pan: np.ndarray,
        gt_cat: dict[int, int],
        pred_pan: np.ndarray,
        pred_cat: dict[int, int],
    ) -> None:
        stats = _match_panoptic_maps(gt_pan, gt_cat, pred_pan, pred_cat)
        self.n_images += 1
        if not stats:
            self.per_image_pqs.append(1.0)
            return
        img_pqs: list[float] = []
        for c, (tp, fp, fn, iou_s) in stats.items():
            self.tot_tp[c] += tp
            self.tot_fp[c] += fp
            self.tot_fn[c] += fn
            self.tot_iou[c] += iou_s
            denom = tp + 0.5 * fp + 0.5 * fn
            img_pqs.append(iou_s / denom if denom > 0 else 0.0)
        self.per_image_pqs.append(float(np.mean(img_pqs)))

    def summarize(self) -> dict[str, Any]:
        active_classes = sorted(set(self.tot_tp) | set(self.tot_fp) | set(self.tot_fn))
        per_class: dict[int, dict[str, float | int]] = {}
        if not active_classes:
            dataset_pq = 1.0
            dataset_sq = 1.0
            dataset_rq = 1.0
        else:
            pqs, sqs, rqs = [], [], []
            for c in active_classes:
                tp = self.tot_tp[c]
                fp = self.tot_fp[c]
                fn = self.tot_fn[c]
                iou_s = self.tot_iou[c]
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
            "image_mean_pq": float(np.mean(self.per_image_pqs)) if self.per_image_pqs else 1.0,
            "per_class": per_class,
            "n_images": int(self.n_images),
        }


def evaluate_dual_track(
    model: torch.nn.Module,
    val_df: pd.DataFrame,
    all_cache: dict[str, Path],
    val_clean_gt: dict[str, list[dict[str, Any]]],
    val_clean_sizes: dict[str, tuple[int, int]],
    device: torch.device,
    fold: int = 0,
    val_version: str = "v2",
    infer_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
    use_restore: bool = False,
    restore_mode: str | None = None,
    arch_type: str = "mask2former",
    fixed_image_size: int | None = None,
    polarity_models: list[torch.nn.Module] | None = None,
    polarity_img_size: int = 256,
    polarity_thresh: float = 0.90,
) -> dict[str, Any]:
    """Stream 1 image at a time on Val-Corrupted and Val-Clean so System RAM stays minimal."""
    model.eval()
    if polarity_models:
        for pm in polarity_models:
            pm.to(device)
            pm.eval()

    val_ids = val_df["image_id"].tolist()
    recipes_v2 = build_val_v2_recipes(val_ids, seed=cfg.SEED + 2026 + fold) if val_version == "v2" else {}
    recipes_v3 = build_val_v3_recipes(val_ids, seed=cfg.SEED + 4046 + fold) if val_version == "v3" else {}

    corr_acc = StreamingPQAccumulator()
    for idx, row in val_df.iterrows():
        iid = str(row["image_id"])
        rgb_c, pan_c, sid_cat = load_cached_sample(all_cache[iid])
        if val_version == "v3":
            rcp_json, partner_ids = recipes_v3[iid]
            p_samples = [load_cached_sample(all_cache[pid]) for pid in partner_ids]
            corr_img, corr_pan, corr_cat = apply_val_corruption_v3(
                rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_samples=p_samples
            )
            del p_samples
        elif val_version == "v2":
            rcp_json, partner_id = recipes_v2[iid]
            partner_sample = load_cached_sample(all_cache[partner_id]) if partner_id else None
            corr_img, corr_pan, corr_cat = apply_val_corruption_v2(
                rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_sample=partner_sample
            )
            del partner_sample
        else:
            corr_img, corr_pan_opt = apply_val_corruption(
                rgb_c, pan_c, str(row["val_corruption_recipe"]), seed=cfg.SEED + int(idx)
            )
            assert corr_pan_opt is not None
            corr_pan = corr_pan_opt
            corr_cat = sid_cat
        del rgb_c, pan_c

        inv_flag = False
        if polarity_models:
            p_inv = predict_polarity_probs(
                corr_img, polarity_models, device, img_size=polarity_img_size, use_hflip_tta=True
            )
            inv_flag = p_inv >= float(polarity_thresh)

        cls_l, mp = predict_raw_queries_unified(
            model,
            corr_img,
            device,
            infer_size=infer_size,
            amp_dtype=amp_dtype,
            use_restore=use_restore,
            restore_mode=restore_mode,
            invert_flag=inv_flag,
            arch_type=arch_type,
            fixed_image_size=fixed_image_size,
            out_max_side=512,
        )
        cls_f, mp_f = filter_queries_to_proposals(cls_l, mp, min_prob=0.25)
        del cls_l, mp
        oh, ow = corr_img.shape[:2]
        pred_pan, pred_cat = fuse_multi_view_proposals(
            [(1.0, "v0", cls_f, mp_f)],
            oh,
            ow,
            score_thresh_by_cat=CONSERVATIVE_THRESHOLDS,
        )
        corr_acc.update(corr_pan, corr_cat, pred_pan, pred_cat)
        del corr_img, corr_pan, pred_pan, cls_f, mp_f
        if (idx + 1) % 10 == 0:
            gc.collect()

    corr_res = corr_acc.summarize()
    gc.collect()

    clean_acc = StreamingPQAccumulator()
    for idx, row in val_df.iterrows():
        iid = str(row["image_id"])
        img_p = resolve_image_path(row["path"], cfg.TRAIN_IMAGES_DIR, image_id=iid)
        ori_val = int(row["exif_orientation"]) if "exif_orientation" in val_df.columns else None
        rgb_full = load_train_rgb_aligned(img_p, exif_orientation=ori_val)
        oh, ow = rgb_full.shape[:2]
        assert (oh, ow) == val_clean_sizes[iid], f"Size mismatch in {iid}"

        cls_l, mp = predict_raw_queries_unified(
            model,
            rgb_full,
            device,
            infer_size=infer_size,
            amp_dtype=amp_dtype,
            use_restore=use_restore,
            restore_mode=restore_mode,
            invert_flag=False,
            arch_type=arch_type,
            fixed_image_size=fixed_image_size,
            out_max_side=512,
        )
        del rgb_full
        cls_f, mp_f = filter_queries_to_proposals(cls_l, mp, min_prob=0.25)
        del cls_l, mp
        p_map, p_cat = fuse_multi_view_proposals(
            [(1.0, "v0", cls_f, mp_f)],
            oh,
            ow,
            score_thresh_by_cat=CONSERVATIVE_THRESHOLDS,
        )
        gt_pan, gt_cat = segments_to_panoptic_map(val_clean_gt.get(iid, []), oh, ow, check_overlap=False)
        clean_acc.update(gt_pan, gt_cat, p_map, p_cat)
        del gt_pan, p_map, cls_f, mp_f
        if (idx + 1) % 10 == 0:
            gc.collect()

    clean_res = clean_acc.summarize()

    if polarity_models:
        for pm in polarity_models:
            pm.to("cpu")

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    combined = 0.7 * float(corr_res["dataset_pq"]) + 0.3 * float(clean_res["dataset_pq"])
    return {
        "combined_pq": float(combined),
        "val_corrupted": corr_res,
        "val_clean": clean_res,
    }


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_combined: float,
    best_clean: float,
    metrics: dict[str, Any],
    pretrained_meta: dict[str, Any],
    args_dict: dict[str, Any],
    include_optim: bool = True,
) -> None:
    """Save pure state_dict + primitive metadata with immediate buffer cleanup and Drive FUSE retry."""
    gc.collect()
    payload: dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config.to_dict(),
        "epoch": int(epoch),
        "best_combined": float(best_combined),
        "best_clean": float(best_clean),
        "metrics": metrics,
        "pretrained_meta": pretrained_meta,
        "train_args": args_dict,
        "score_thresh_by_cat": dict(CONSERVATIVE_THRESHOLDS),
    }
    if include_optim:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scheduler_state_dict"] = scheduler.state_dict()
    is_drive = str(path).startswith("/content/drive")
    for _attempt in range(3):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if is_drive:
                # Google Drive FUSE often fails on atomic .tmp -> .pt os.replace; stage locally & copyfile
                local_tmp = Path("/tmp") / f"{path.stem}_{os.getpid()}.pt"
                torch.save(payload, local_tmp)
                try:
                    shutil.copyfile(local_tmp, path)
                finally:
                    local_tmp.unlink(missing_ok=True)
            else:
                tmp_p = path.with_suffix(".tmp.pt")
                torch.save(payload, tmp_p)
                os.replace(tmp_p, path)
            break
        except OSError:
            if _attempt == 2:
                del payload
                gc.collect()
                raise
            time.sleep(2)
    del payload
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pure-Vision Panoptic Model (M2F / EoMT) for Task 4")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-name", type=str, default="facebook/mask2former-swin-large-ade-panoptic")
    parser.add_argument("--num-queries", type=int, default=0, help="0 = auto (250 M2F, native 200 EoMT)")
    parser.add_argument("--train-size", type=int, default=768)
    parser.add_argument("--infer-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--aug-version", type=str, default="v2", choices=["v1", "v2", "v3"])
    parser.add_argument("--aug-strength", type=str, default="strong", choices=["strong", "light"])
    parser.add_argument("--mosaic-prob", type=float, default=0.15)
    parser.add_argument("--cutmix-prob", type=float, default=0.20)
    parser.add_argument("--canonical-upright", action="store_true", help="Canonicalize naturally rotated GT samples in V3")
    parser.add_argument("--v3-rot-prob", type=float, default=0.18, help="90/180/270 prob in V3 augmentation")
    parser.add_argument("--v3-clean-prob", type=float, default=0.25, help="Clean/mild fraction in V3 augmentation")
    parser.add_argument("--grad-clip", type=float, default=1.5, help="Max gradient norm clipping (1.5 unchokes M2F)")
    parser.add_argument("--semantic-init", action="store_true", help="Map pretrained ADE/COCO id2label prototypes into Task-4 head")
    parser.add_argument("--no-semantic-init", action="store_true", help="Force random 4-class head init even on V3")
    parser.add_argument("--use-restore", action="store_true", help="Apply deterministic restoration in train & val")
    parser.add_argument(
        "--restore-mode",
        type=str,
        default="auto",
        choices=["auto", "none", "wb_dark", "chroma_mild", "dual_tta", "full"],
        help="Eval restoration mode (wb_dark / chroma_mild / dual_tta fix tint, dark & chroma grain with zero edge blur)",
    )
    parser.add_argument("--val-version", type=str, default="v3", choices=["v1", "v2", "v3"])
    parser.add_argument("--polarity-dir", type=str, default="", help="Optional polarity checkpoint dir for val eval")
    parser.add_argument("--polarity-thresh", type=float, default=0.90)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-last-every", type=int, default=2, help="Sync local_last_path -> save_dir/last.pt every K epochs")
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--num-workers", type=int, default=0, help="Default 0 avoids fork() heap duplication on Colab RAM")
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--pseudo-dir", type=str, default="", help="Optional pseudo-labeled test .npz dir")
    parser.add_argument("--pseudo-ratio", type=float, default=0.40)
    parser.add_argument("--save-dir", type=str, default=str(cfg.MODELS_DIR / "panoptic_v2_f0"))
    parser.add_argument("--local-last-path", type=str, default="")
    parser.add_argument("--init-weights", type=str, default="", help="Optional .pt checkpoint for warm-start weights only")
    parser.add_argument("--resume", type=str, default="", help="Optional last.pt to resume exact epoch/optimizer")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing if supported")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    args = parser.parse_args()

    seed_everything(cfg.SEED + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    has_resume = bool(args.resume and Path(args.resume).is_file())
    has_init = bool((not has_resume) and args.init_weights and Path(args.init_weights).is_file())

    if has_resume:
        model, resume_meta = load_panoptic_checkpoint(args.resume, device)
        pretrained_meta = dict(resume_meta.get("pretrained_meta", {}))
        arch_type = str(resume_meta.get("arch_type", pretrained_meta.get("arch_type", "mask2former")))
        fixed_image_size = resume_meta.get("fixed_image_size", pretrained_meta.get("fixed_image_size"))
    elif has_init:
        model, init_meta = load_panoptic_checkpoint(args.init_weights, device)
        pretrained_meta = dict(init_meta.get("pretrained_meta", {}))
        pretrained_meta["warm_started_from"] = str(args.init_weights)
        arch_type = str(init_meta.get("arch_type", pretrained_meta.get("arch_type", "mask2former")))
        fixed_image_size = init_meta.get("fixed_image_size", pretrained_meta.get("fixed_image_size"))
        print(f"Warm-started model weights from {args.init_weights} (fresh optimizer & schedule)", flush=True)
    else:
        use_sem_init = bool((args.semantic_init or args.aug_version == "v3") and not args.no_semantic_init)
        model, pretrained_meta = build_pure_vision_panoptic_model(
            model_name=args.model_name,
            num_labels=4,
            num_queries=(args.num_queries if args.num_queries > 0 else None),
            seed=cfg.SEED,
            from_pretrained_weights=True,
            semantic_init=use_sem_init,
        )
        print(f"Model init: {pretrained_meta.get('modifications', '')}", flush=True)
        arch_type = str(pretrained_meta["arch_type"])
        fixed_image_size = pretrained_meta.get("fixed_image_size")
        model.to(device)

    pretrained_meta["arch_type"] = arch_type
    pretrained_meta["use_restore"] = bool(args.use_restore)
    pretrained_meta["aug_version"] = str(args.aug_version)

    if args.grad_checkpoint and getattr(model, "supports_gradient_checkpointing", False):
        try:
            model.gradient_checkpointing_enable()
            print("Enabled gradient checkpointing to conserve VRAM.", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not enable gradient checkpointing: {exc}", flush=True)

    eff_train_size = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else int(args.train_size)
    eff_infer_size = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else int(args.infer_size)

    folds_df = pd.read_parquet(cfg.FOLDS_PATH)
    train_df = folds_df[folds_df["fold"] != args.fold].reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == args.fold].reset_index(drop=True)

    with timer("Build/Load 1280px Panoptic Cache"):
        all_cache = build_or_load_panoptic_cache(folds_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)

    # Read compact RLE JSON lookup for Val-Clean (only ~12 MB; avoids holding 61 decoded maps in RAM)
    val_ids = val_df["image_id"].tolist()
    val_id_set = set(val_ids)
    val_clean_gt: dict[str, list[dict[str, Any]]] = {}
    val_clean_sizes: dict[str, tuple[int, int]] = {}
    with open(cfg.TRAIN_ANN_PATH, "r") as f:
        for r in csv.DictReader(f):
            iid = r[cfg.ID_COL]
            if iid in val_id_set:
                segs = json.loads(r[cfg.TARGET_COL])
                val_clean_gt[iid] = segs
                if segs:
                    sh, sw = segs[0]["segmentation"]["size"]
                    val_clean_sizes[iid] = (int(sh), int(sw))
                else:
                    row_m = val_df[val_df["image_id"] == iid].iloc[0]
                    val_clean_sizes[iid] = (int(row_m["height"]), int(row_m["width"]))

    pseudo_paths = load_pseudo_cache_dir(args.pseudo_dir)
    if pseudo_paths:
        print(f"Loaded {len(pseudo_paths)} pseudo-labeled test caches (ratio={args.pseudo_ratio:.2f}).", flush=True)

    max_inst = min(180, max(10, int(pretrained_meta.get("num_queries", 200)) - 10))
    train_ds = Task4PanopticDataset(
        train_df,
        all_cache,
        train_size=eff_train_size,
        is_train=True,
        aug_strength=args.aug_strength,
        aug_version=args.aug_version,
        mosaic_prob=args.mosaic_prob,
        cutmix_prob=args.cutmix_prob,
        use_restore=args.use_restore,
        pseudo_cache_paths=pseudo_paths,
        pseudo_ratio=args.pseudo_ratio,
        max_instances=max_inst,
        seed=cfg.SEED + args.fold * 1000,
        canonical_upright=bool(args.canonical_upright or args.aug_version == "v3"),
        v3_rot_prob=float(args.v3_rot_prob),
        v3_clean_prob=float(args.v3_clean_prob),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_panoptic_batch,
        drop_last=False,
        generator=torch.Generator().manual_seed(cfg.SEED + args.fold),
    )

    param_groups = get_differential_param_groups(
        model, lr=args.lr, arch_type=arch_type, backbone_lr_mult=args.backbone_lr_mult
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = min(total_steps // 4, 2 * steps_per_epoch)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    start_epoch = 1
    best_combined = -1.0
    best_clean = -1.0
    if has_resume:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "optimizer_state_dict" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in r_ckpt:
            scheduler.load_state_dict(r_ckpt["scheduler_state_dict"])
        start_epoch = int(r_ckpt["epoch"]) + 1
        best_combined = float(r_ckpt.get("best_combined", -1.0))
        best_clean = float(r_ckpt.get("best_clean", -1.0))
        del r_ckpt
        gc.collect()
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_combined={best_combined:.5f})", flush=True)

    polarity_models: list[torch.nn.Module] = []
    polarity_img_sz = 256
    if args.polarity_dir and Path(args.polarity_dir).is_dir():
        polarity_models, polarity_img_sz = load_polarity_ensemble(args.polarity_dir, torch.device("cpu"))
        print(f"Loaded {len(polarity_models)} polarity models for Val-Corrupted eval.", flush=True)

    print(
        f"Training [{arch_type}] {pretrained_meta.get('model_name', args.model_name)} | Fold {args.fold} | "
        f"len={len(train_ds)} val={len(val_df)} | train_sz={eff_train_size} infer_sz={eff_infer_size} "
        f"amp={amp_dtype} aug={args.aug_version} restore={args.use_restore} workers={args.num_workers}",
        flush=True,
    )

    hist_path = save_dir / "train_history.json"
    history: list[dict[str, Any]] = []
    if has_resume and hist_path.is_file():
        try:
            with open(hist_path, "r") as hf:
                history = json.load(hf)
        except Exception:
            history = []

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_ds.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        grad_norms: list[float] = []
        effective_steps = (
            min(len(train_loader), args.max_steps_per_epoch)
            if args.max_steps_per_epoch > 0
            else len(train_loader)
        )

        for step_idx, batch in enumerate(train_loader, start=1):
            if step_idx > effective_steps:
                break
            pv = batch["pixel_values"].to(device, non_blocking=True)
            ml = [m.to(device, non_blocking=True) for m in batch["mask_labels"]]
            cl = [c.to(device, non_blocking=True) for c in batch["class_labels"]]

            if amp_dtype is not None and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(pixel_values=pv, mask_labels=ml, class_labels=cl)
                    loss = out.loss / float(args.grad_accum)
            else:
                out = model(pixel_values=pv, mask_labels=ml, class_labels=cl)
                loss = out.loss / float(args.grad_accum)

            if not torch.isfinite(out.loss):
                print(
                    f"  [WARN] Non-finite loss at epoch {epoch} step {step_idx}; skipping microbatch",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                del pv, ml, cl, out, loss
                continue

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(out.loss.detach().item())
            n_batches += 1
            del pv, ml, cl, out, loss

            if step_idx % args.grad_accum == 0 or step_idx == effective_steps:
                if use_scaler:
                    scaler.unscale_(optimizer)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip)))
                if math.isfinite(gn):
                    grad_norms.append(gn)
                if use_scaler:
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                else:
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(1, n_batches)
        avg_gn = float(np.mean(grad_norms)) if grad_norms else 0.0
        cur_lr = float(optimizer.param_groups[-1]["lr"])
        log_line = f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | grad={avg_gn:.2f} | lr={cur_lr:.2e}"

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        metrics: dict[str, Any] = {"epoch": epoch, "train_loss": avg_loss}
        eff_restore_mode = None if args.restore_mode == "auto" else str(args.restore_mode)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            eval_res = evaluate_dual_track(
                model,
                val_df,
                all_cache,
                val_clean_gt,
                val_clean_sizes,
                device,
                fold=args.fold,
                val_version=args.val_version,
                infer_size=eff_infer_size,
                amp_dtype=amp_dtype,
                use_restore=args.use_restore,
                restore_mode=eff_restore_mode,
                arch_type=arch_type,
                fixed_image_size=fixed_image_size,
                polarity_models=polarity_models,
                polarity_img_size=polarity_img_sz,
                polarity_thresh=args.polarity_thresh,
            )
            metrics.update(eval_res)
            c_pq = float(eval_res["val_clean"]["dataset_pq"])
            d_pq = float(eval_res["val_corrupted"]["dataset_pq"])
            comb = float(eval_res["combined_pq"])
            pc_clean = {k: round(v["pq"], 3) for k, v in eval_res["val_clean"]["per_class"].items()}
            pc_corr = {k: round(v["pq"], 3) for k, v in eval_res["val_corrupted"]["per_class"].items()}
            log_line += (
                f" | CleanPQ={c_pq:.5f} {pc_clean} | "
                f"Corr-{args.val_version}={d_pq:.5f} {pc_corr} | Combined={comb:.5f}"
            )

            if comb > best_combined:
                best_combined = comb
                _save_checkpoint(
                    save_dir / "best_combined.pt",
                    model, optimizer, scheduler, epoch, best_combined, best_clean,
                    metrics, pretrained_meta, vars(args), include_optim=False,
                )
            if c_pq > best_clean:
                best_clean = c_pq
                _save_checkpoint(
                    save_dir / "best_clean.pt",
                    model, optimizer, scheduler, epoch, best_combined, best_clean,
                    metrics, pretrained_meta, vars(args), include_optim=False,
                )

        if args.local_last_path:
            local_p = Path(args.local_last_path)
            _save_checkpoint(
                local_p,
                model, optimizer, scheduler, epoch, best_combined, best_clean,
                metrics, pretrained_meta, vars(args), include_optim=True,
            )
            if epoch % max(1, int(args.save_last_every)) == 0 or epoch % args.eval_every == 0 or epoch == args.epochs:
                try:
                    if str(save_dir).startswith("/content/drive"):
                        safe_copy_file(local_p, save_dir / "last.pt")
                    else:
                        save_dir.mkdir(parents=True, exist_ok=True)
                        tmp_drive = save_dir / "last.tmp.pt"
                        shutil.copy2(local_p, tmp_drive)
                        os.replace(tmp_drive, save_dir / "last.pt")
                except OSError as _exc:
                    print(f"  [WARN] Drive sync failed for last.pt (local copy intact): {_exc}", flush=True)
        else:
            _save_checkpoint(
                save_dir / "last.pt",
                model, optimizer, scheduler, epoch, best_combined, best_clean,
                metrics, pretrained_meta, vars(args), include_optim=True,
            )
        history.append(metrics)
        _hist_written = False
        try:
            safe_write_text(json.dumps(history, indent=2), hist_path)
            _hist_written = True
        except OSError:
            _hist_written = False
        if not _hist_written:
            _fallback_hist = (
                (Path(args.local_last_path).parent if args.local_last_path else Path("/tmp"))
                / f"{save_dir.name}_train_history.json"
            )
            _fallback_hist.parent.mkdir(parents=True, exist_ok=True)
            with open(_fallback_hist, "w") as f:
                json.dump(history, f, indent=2)
            print(f"  [WARN] Drive FUSE lag writing {hist_path}; saved fallback {_fallback_hist}", flush=True)
        print(log_line, flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"Done! Best Combined PQ={best_combined:.5f} | Best Clean PQ={best_clean:.5f} | Saved to {save_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
