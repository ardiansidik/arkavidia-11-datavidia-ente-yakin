"""Dedicated Pure-Vision Cat-1 (Stuff: Wall/Floor/Ceiling) Semantic Boundary Specialist (SegFormer ADE)."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
import csv
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from shared.utils import timer
from task_4.src.corruptions import (
    apply_cutmix_panoptic,
    apply_d4_transform,
    apply_mosaic_2x2_v3,
    apply_photometric_degradations_v3,
    apply_train_augmentation_v3,
    apply_val_corruption_v2,
    build_val_v2_recipes,
    resize_img_and_pan,
)
from task_4.src.dataset import (
    build_or_load_panoptic_cache,
    load_cached_sample,
    load_train_rgb_aligned,
    normalize_image_tensor,
    resolve_image_path,
)
from task_4.src.metrics import segments_to_panoptic_map
from task_4.src.models import (
    assert_pure_vision_name,
    compute_pad_and_resize_shape,
    resolve_amp_dtype,
)
from task_4.src.polarity import load_polarity_ensemble, predict_polarity_probs
from task_4.src.restore import restore_image_conditional

_ADE_STUFF_NAMES: set[str] = {
    "wall",
    "floor",
    "flooring",
    "ceiling",
    "column",
    "pillar",
    "stage",
}


def build_pure_vision_stuff_model(
    model_name: str = "nvidia/segformer-b5-finetuned-ade-640-640",
    seed: int = cfg.SEED,
    from_pretrained_weights: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build pure-vision 1-channel SegFormer Stuff segmenter initialized from ADE20K wall/floor/ceiling."""
    import transformers
    from transformers import AutoConfig, SegformerForSemanticSegmentation

    assert_pure_vision_name(model_name)
    src_cfg = AutoConfig.from_pretrained(model_name)
    arch_type = str(getattr(src_cfg, "model_type", "segformer")).lower()
    assert_pure_vision_name(model_name, arch_type)

    dst_cfg = AutoConfig.from_pretrained(model_name)
    dst_cfg.num_labels = 1
    dst_cfg.id2label = {0: "Alfa_Stuff"}
    dst_cfg.label2id = {"Alfa_Stuff": 0}
    dst_model = SegformerForSemanticSegmentation(dst_cfg)

    mod_desc = f"Pure-vision segformer initialized from {model_name}; binary Cat 1 (Stuff) head"
    if from_pretrained_weights:
        seed_everything(seed)
        src_model = SegformerForSemanticSegmentation.from_pretrained(model_name)
        src_sd = src_model.state_dict()
        dst_sd = dst_model.state_dict()

        id2label = getattr(src_cfg, "id2label", {}) or {}
        stuff_src_ids: list[int] = []
        other_src_ids: list[int] = []
        for rk, rname in id2label.items():
            try:
                sid = int(rk)
            except (TypeError, ValueError):
                continue
            p0 = str(rname).split(",")[0].strip().lower()
            if p0 in _ADE_STUFF_NAMES:
                stuff_src_ids.append(sid)
            else:
                other_src_ids.append(sid)

        new_sd: dict[str, torch.Tensor] = {}
        for k, dst_t in dst_sd.items():
            if k in src_sd and src_sd[k].shape == dst_t.shape:
                new_sd[k] = src_sd[k].clone()
            elif k in src_sd and k.startswith("decode_head.classifier.") and stuff_src_ids and other_src_ids:
                src_w = src_sd[k]
                new_sd[k] = (src_w[stuff_src_ids].mean(dim=0, keepdim=True) - src_w[other_src_ids].mean(dim=0, keepdim=True)).clone()
            else:
                new_sd[k] = dst_t.clone()

        dst_model.load_state_dict(new_sd, strict=True)
        del src_model, src_sd, new_sd
        gc.collect()
        mod_desc += f"; classifier contrast-init from {len(stuff_src_ids)} ADE stuff vs {len(other_src_ids)} non-stuff classes."

    meta = {
        "arch_type": "segformer_stuff",
        "model_name": model_name,
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "num_labels": 1,
        "pure_vision_verified": True,
        "modifications": mod_desc,
    }
    return dst_model, meta


def load_stuff_checkpoint(
    ckpt_path: Path | str,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load pure state_dict SegFormer Stuff checkpoint with zero custom pickled classes."""
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = SegformerConfig.from_dict(ckpt["model_config"])
    model = SegformerForSemanticSegmentation(mcfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    meta = {
        k: v
        for k, v in ckpt.items()
        if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict")
    }
    del ckpt
    gc.collect()
    model.to(device)
    model.eval()
    return model, meta


class StuffBinaryDataset(Dataset):
    """V3 panoptic-derived binary Cat-1 Stuff dataset at configurable resolution."""

    def __init__(
        self,
        folds_df: pd.DataFrame,
        cache_paths: dict[str, Path],
        train_size: int = 512,
        mosaic_prob: float = 0.15,
        cutmix_prob: float = 0.15,
        seed: int = cfg.SEED,
    ) -> None:
        self.image_ids = folds_df["image_id"].tolist()
        self.cache_paths = cache_paths
        self.train_size = int(train_size)
        self.mosaic_prob = float(mosaic_prob)
        self.cutmix_prob = float(cutmix_prob)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self._epoch * 73_009 + idx)
        iid = self.image_ids[idx]
        u = float(rng.random())

        if self.mosaic_prob > 0.0 and len(self.image_ids) >= 4 and u < self.mosaic_prob:
            other_idx = rng.choice(len(self.image_ids), size=3, replace=False).tolist()
            base_s = load_cached_sample(self.cache_paths[iid])
            others = [load_cached_sample(self.cache_paths[self.image_ids[j]]) for j in other_idx]
            img_aug, pan_aug, seg_cat = apply_mosaic_2x2_v3([base_s] + others, self.train_size, rng, invert_prob=0.05)
        elif self.cutmix_prob > 0.0 and len(self.image_ids) >= 2 and u < (self.mosaic_prob + self.cutmix_prob):
            other_j = int(rng.integers(0, len(self.image_ids)))
            base_s = load_cached_sample(self.cache_paths[iid])
            donor_s = load_cached_sample(self.cache_paths[self.image_ids[other_j]])
            img_aug, pan_aug, seg_cat = apply_cutmix_panoptic(
                base_s, [donor_s], target_size=self.train_size, rng=rng, cover_crop=True, per_patch_photo=True
            )
            img_aug = apply_photometric_degradations_v3(img_aug, rng, invert_prob=0.04, clean_prob=0.30)
        else:
            rgb, pan, seg_cat = load_cached_sample(self.cache_paths[iid])
            img_aug, pan_aug = apply_train_augmentation_v3(
                rgb, pan, self.train_size, rng, aug_strength="strong", rot_prob=0.25, clean_prob=0.0, invert_prob=0.0
            )
            img_aug = apply_photometric_degradations_v3(img_aug, rng, invert_prob=0.05, clean_prob=0.25)

        stuff_sids = [int(s) for s, c in seg_cat.items() if int(c) in cfg.STUFF_CLASSES]
        y_bin = np.isin(pan_aug, stuff_sids).astype(np.float32) if stuff_sids else np.zeros_like(pan_aug, dtype=np.float32)
        return normalize_image_tensor(img_aug), torch.from_numpy(y_bin)


def _soft_dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0
    dice = 1.0 - ((2.0 * inter + 1.0) / denom).mean()
    return 0.5 * bce + 0.5 * dice


@torch.inference_mode()
def predict_stuff_prob_map(
    model: nn.Module,
    img_u8: np.ndarray,
    device: torch.device,
    infer_size: int = 640,
    amp_dtype: torch.dtype | None = None,
    use_hflip_tta: bool = True,
    restore_mode: str = "wb_dark",
    invert_flag: bool = False,
    out_max_side: int | None = 512,
) -> np.ndarray:
    """Predict Cat-1 Stuff probability map (out_h, out_w) in [0,1] via aspect-preserved SegFormer + optional hflip."""
    oh, ow = img_u8.shape[:2]
    geom = compute_pad_and_resize_shape(oh, ow, infer_size=infer_size, arch_type="mask2former")
    rh, rw = geom["rh"], geom["rw"]
    rs_img, _ = resize_img_and_pan(img_u8, None, rh, rw)
    if restore_mode != "none" or invert_flag:
        do_denoise = restore_mode in ("full", "chroma_mild", "dual_tta")
        d_mode = "full" if restore_mode == "full" else "chroma_mild"
        do_wb_dark = restore_mode in ("wb_dark", "chroma_mild", "dual_tta", "full")
        rs_img, _ = restore_image_conditional(
            rs_img,
            enable_denoise=do_denoise,
            enable_wb=do_wb_dark,
            enable_dark=do_wb_dark,
            invert_flag=invert_flag,
            denoise_mode=d_mode,
        )

    def _single_prob(arr_u8: np.ndarray) -> torch.Tensor:
        pv = normalize_image_tensor(arr_u8)
        pad = torch.zeros((1, 3, geom["pad_h"], geom["pad_w"]), dtype=torch.float32)
        pad[0, :, :rh, :rw] = pv
        pad = pad.to(device, non_blocking=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(pixel_values=pad)
        else:
            out = model(pixel_values=pad)
        up = F.interpolate(out.logits.float(), size=(geom["pad_h"], geom["pad_w"]), mode="bilinear", align_corners=False)
        crop = up[:, 0, :rh, :rw]
        return torch.sigmoid(crop)[0]

    p0 = _single_prob(rs_img)
    if use_hflip_tta:
        p1 = torch.flip(_single_prob(np.ascontiguousarray(np.fliplr(rs_img))), dims=[1])
        p_comb = 0.5 * (p0 + p1)
    else:
        p_comb = p0

    if out_max_side is not None and max(oh, ow) > int(out_max_side):
        sc = float(out_max_side) / float(max(oh, ow))
        out_h = max(16, int(round(oh * sc)))
        out_w = max(16, int(round(ow * sc)))
    elif out_max_side is not None:
        out_h, out_w = oh, ow
    else:
        out_h, out_w = geom["crop_h"], geom["crop_w"]

    res = F.interpolate(p_comb[None, None, :, :], size=(out_h, out_w), mode="bilinear", align_corners=False)
    return np.clip(res[0, 0].cpu().numpy(), 0.0, 1.0).astype(np.float16)


def _eval_stuff_iou(
    model: nn.Module,
    val_df: pd.DataFrame,
    all_cache: dict[str, Path],
    val_clean_gt: dict[str, list[dict[str, Any]]],
    val_clean_sizes: dict[str, tuple[int, int]],
    device: torch.device,
    fold: int,
    infer_size: int,
    amp_dtype: torch.dtype | None,
    polarity_models: list[nn.Module],
    polarity_img_sz: int,
) -> tuple[float, float]:
    val_ids = val_df["image_id"].tolist()
    recipes_v2 = build_val_v2_recipes(val_ids, seed=cfg.SEED + 2026 + fold)
    clean_ious: list[float] = []
    corr_ious: list[float] = []

    for idx, row in val_df.iterrows():
        iid = str(row["image_id"])
        # Clean
        img_p = resolve_image_path(row["path"], cfg.TRAIN_IMAGES_DIR, image_id=iid)
        ori = int(row["exif_orientation"]) if "exif_orientation" in val_df.columns else None
        rgb = load_train_rgb_aligned(img_p, exif_orientation=ori)
        oh, ow = rgb.shape[:2]
        pm_c = predict_stuff_prob_map(
            model, rgb, device, infer_size=infer_size, amp_dtype=amp_dtype, use_hflip_tta=True, restore_mode="wb_dark", out_max_side=512
        )
        gt_pan, gt_cat = segments_to_panoptic_map(val_clean_gt.get(iid, []), oh, ow, check_overlap=False)
        gt_s = np.isin(gt_pan, [s for s, c in gt_cat.items() if int(c) in cfg.STUFF_CLASSES])
        pr_s = (
            F.interpolate(torch.from_numpy(pm_c.astype(np.float32))[None, None], size=(oh, ow), mode="bilinear", align_corners=False)[0, 0].numpy()
            >= 0.50
        )
        inter = float(np.count_nonzero(gt_s & pr_s))
        union = float(np.count_nonzero(gt_s | pr_s))
        if np.any(gt_s):
            clean_ious.append(inter / max(1.0, union))
        del rgb, gt_pan, pm_c

        # Corrupted V2
        rgb_c, pan_c, sid_cat = load_cached_sample(all_cache[iid])
        rcp_json, partner_id = recipes_v2[iid]
        partner_s = load_cached_sample(all_cache[partner_id]) if partner_id else None
        c_img, c_pan, c_cat = apply_val_corruption_v2(rgb_c, pan_c, sid_cat, rcp_json, seed=cfg.SEED + idx, partner_sample=partner_s)
        del partner_s, rgb_c, pan_c
        inv_f = False
        if polarity_models:
            inv_f = predict_polarity_probs(c_img, polarity_models, device, img_size=polarity_img_sz) >= 0.88
        pm_d = predict_stuff_prob_map(
            model, c_img, device, infer_size=infer_size, amp_dtype=amp_dtype, use_hflip_tta=True, restore_mode="wb_dark", invert_flag=inv_f, out_max_side=512
        )
        ch, cw = c_img.shape[:2]
        gt_sd = np.isin(c_pan, [s for s, c in c_cat.items() if int(c) in cfg.STUFF_CLASSES])
        pr_sd = (
            F.interpolate(torch.from_numpy(pm_d.astype(np.float32))[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0].numpy()
            >= 0.50
        )
        inter_d = float(np.count_nonzero(gt_sd & pr_sd))
        union_d = float(np.count_nonzero(gt_sd | pr_sd))
        if np.any(gt_sd):
            corr_ious.append(inter_d / max(1.0, union_d))
        del c_img, c_pan, pm_d

    c_iou = float(np.mean(clean_ious)) if clean_ious else 0.0
    d_iou = float(np.mean(corr_ious)) if corr_ious else 0.0
    return c_iou, d_iou


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pure-Vision SegFormer Cat-1 Stuff Boundary Specialist")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-name", type=str, default="nvidia/segformer-b5-finetuned-ade-640-640")
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--infer-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--polarity-dir", type=str, default="")
    parser.add_argument("--save-dir", type=str, default=str(cfg.MODELS_DIR / "stuff_segformer_b5_f0"))
    args = parser.parse_args()

    seed_everything(cfg.SEED + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model, meta = build_pure_vision_stuff_model(args.model_name, seed=cfg.SEED)
    model.to(device)
    print(meta["modifications"], flush=True)

    folds_df = pd.read_parquet(cfg.FOLDS_PATH)
    train_df = folds_df[folds_df["fold"] != args.fold].reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == args.fold].reset_index(drop=True)
    with timer("Build/Load 1280px Cache"):
        all_cache = build_or_load_panoptic_cache(folds_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)

    val_ids = set(val_df["image_id"].tolist())
    val_clean_gt: dict[str, list[dict[str, Any]]] = {}
    val_clean_sizes: dict[str, tuple[int, int]] = {}
    with open(cfg.TRAIN_ANN_PATH, "r") as f:
        for r in csv.DictReader(f):
            iid = r[cfg.ID_COL]
            if iid in val_ids:
                segs = json.loads(r[cfg.TARGET_COL])
                val_clean_gt[iid] = segs
                if segs:
                    sh, sw = segs[0]["segmentation"]["size"]
                    val_clean_sizes[iid] = (int(sh), int(sw))

    train_ds = StuffBinaryDataset(train_df, all_cache, train_size=args.train_size, seed=cfg.SEED + args.fold * 101)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

    enc_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "decode_head" in n:
            head_params.append(p)
        else:
            enc_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr * args.backbone_lr_mult}, {"params": head_params, "lr": args.lr}],
        weight_decay=0.02,
    )
    steps_per_ep = math.ceil(len(train_loader) / max(1, args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_ep), eta_min=1e-6)

    pol_models, pol_sz = load_polarity_ensemble(args.polarity_dir, device) if args.polarity_dir else ([], 256)
    best_comb = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        train_ds.set_epoch(ep)
        opt.zero_grad(set_to_none=True)
        run_l = 0.0
        n_b = 0
        for step_idx, (pv, yb) in enumerate(train_loader, start=1):
            pv = pv.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(pixel_values=pv)
                    logits_up = F.interpolate(out.logits.float(), size=yb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
                    loss = _soft_dice_bce_loss(logits_up, yb) / float(args.grad_accum)
            else:
                out = model(pixel_values=pv)
                logits_up = F.interpolate(out.logits.float(), size=yb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
                loss = _soft_dice_bce_loss(logits_up, yb) / float(args.grad_accum)

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_l += float(loss.item()) * float(args.grad_accum)
            n_b += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                if use_scaler:
                    old_s = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= old_s:
                        sched.step()
                else:
                    opt.step()
                    sched.step()
                opt.zero_grad(set_to_none=True)

        msg = f"[StuffSeg F{args.fold}] ep {ep:02d}/{args.epochs} | loss={run_l / max(1, n_b):.4f}"
        if ep % args.eval_every == 0 or ep == args.epochs:
            c_iou, d_iou = _eval_stuff_iou(
                model, val_df, all_cache, val_clean_gt, val_clean_sizes, device, args.fold, args.infer_size, amp_dtype, pol_models, pol_sz
            )
            comb = 0.30 * c_iou + 0.70 * d_iou
            msg += f" | CleanIoU={c_iou:.5f} | CorrV2IoU={d_iou:.5f} | Comb={comb:.5f}"
            if comb > best_comb:
                best_comb = comb
                payload = {
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_config": model.config.to_dict(),
                    "pretrained_meta": meta,
                    "epoch": ep,
                    "clean_iou": c_iou,
                    "corr_iou": d_iou,
                    "combined_iou": comb,
                }
                dst_p = save_dir / "best_combined.pt"
                for attempt in range(3):
                    try:
                        dst_p.parent.mkdir(parents=True, exist_ok=True)
                        if str(dst_p).startswith("/content/drive"):
                            fd, tmp_name = tempfile.mkstemp(prefix="stuff_best_", suffix=".pt", dir="/tmp")
                            os.close(fd)
                            tmp_p = Path(tmp_name)
                            try:
                                torch.save(payload, tmp_p)
                                shutil.copyfile(tmp_p, dst_p)
                            finally:
                                tmp_p.unlink(missing_ok=True)
                        else:
                            torch.save(payload, dst_p)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        print(f"[WARN] stuff_seg save retry {attempt + 1}/2: {exc}", flush=True)
                        time.sleep(1.5)
        print(msg, flush=True)


if __name__ == "__main__":
    main()
