"""Pure-Vision 5-Fold ResNet34 Color-Inversion (Negative Polarity) Detector for Task 4.

Distinguishes genuinely color-inverted images (255 - x) from natural, dark, blurry, noisy,
and multiplicatively color-filtered images strictly in-fold on locked folds.parquet.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet34_Weights, resnet34

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from task_4.src.corruptions import (
    _sample_color_filter_gains,
    apply_d4_transform,
    apply_gaussian_blur,
    apply_local_blur_or_blob,
    apply_motion_blur,
    apply_multiplicative_color_filter,
    apply_rgb_gaussian_noise,
    apply_val_corruption_v2,
    build_val_v2_recipes,
)
from task_4.src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_or_load_panoptic_cache,
    load_cached_sample,
    normalize_image_tensor,
)


def build_polarity_resnet34(pretrained: bool = True) -> nn.Module:
    """Build 100% pure-vision ImageNet-pretrained ResNet34 binary classifier (1 logit)."""
    weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet34(weights=weights)
    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, 1)
    return model


class PolarityTrainDataset(Dataset):
    """Generates balanced normal (y=0) and inverted (y=1) corrupted views on-the-fly from RGB arrays."""

    def __init__(
        self,
        images_rgb: list[np.ndarray],
        img_size: int = 256,
        seed: int = cfg.SEED,
    ) -> None:
        self.images_rgb = images_rgb
        self.img_size = int(img_size)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        # Both normal and inverted sample per image per epoch
        return len(self.images_rgb) * 2

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_idx = idx // 2
        label = float(idx % 2)  # 0.0 normal, 1.0 inverted
        rng = np.random.default_rng(self.seed + self._epoch * 100_003 + idx)

        arr = self.images_rgb[img_idx].copy()
        h, w = arr.shape[:2]

        # Random crop (70%-100% side) or full resize to 256x256
        if float(rng.random()) < 0.55 and min(h, w) >= 64:
            frac = float(rng.uniform(0.70, 0.98))
            ch = max(32, int(round(h * frac)))
            cw = max(32, int(round(w * frac)))
            y0 = int(rng.integers(0, max(1, h - ch + 1)))
            x0 = int(rng.integers(0, max(1, w - cw + 1)))
            arr = arr[y0 : y0 + ch, x0 : x0 + cw]

        rs = np.asarray(
            Image.fromarray(arr, mode="RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

        # Random D4 transform
        d4 = int(rng.integers(0, 8))
        rs, _ = apply_d4_transform(rs, None, d4)

        # Apply inversion either before or after color/blur/noise (both occur in test/V2!)
        invert_first = bool(label > 0.5 and float(rng.random()) < 0.5)
        invert_last = bool(label > 0.5 and not invert_first)

        if invert_first:
            rs = 255 - rs

        if float(rng.random()) < 0.30:
            if float(rng.random()) < 0.50:
                rs = apply_gaussian_blur(rs, float(rng.uniform(0.6, 2.2)))
            else:
                ks = int(rng.choice([5, 7, 9, 11]))
                rs = apply_motion_blur(rs, ks, float(rng.uniform(0.0, 180.0)))

        gains = _sample_color_filter_gains(rng) if float(rng.random()) < 0.55 else [1.0, 1.0, 1.0]
        luma_sc = float(rng.uniform(0.22, 0.52)) if float(rng.random()) < 0.16 else float(rng.uniform(0.68, 1.05))
        cont_sc = float(rng.uniform(0.82, 1.12))
        to_gray = float(rng.random()) < 0.05
        rs = apply_multiplicative_color_filter(
            rs,
            channel_gains=gains,
            luma_scale=luma_sc,
            contrast_scale=cont_sc,
            invert=invert_last,
            to_gray=to_gray,
        )

        if float(rng.random()) < 0.20:
            rs = apply_local_blur_or_blob(rs, rng, mode="auto")

        if float(rng.random()) < 0.60:
            # Noise scaled to 256px equivalent of 640-1024px test sigma
            rs = apply_rgb_gaussian_noise(rs, float(rng.uniform(6.0, 26.0)), rng)

        ten = normalize_image_tensor(rs, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return ten, torch.tensor([label], dtype=torch.float32)


def load_polarity_ensemble(
    polarity_dir: Path | str | None,
    device: torch.device,
) -> tuple[list[torch.nn.Module], int]:
    """Load all polarity_f*.pt checkpoints from a directory into eval mode."""
    if not polarity_dir:
        return [], 256
    pdir = Path(polarity_dir)
    if not pdir.is_dir():
        return [], 256
    ckpts = sorted(pdir.glob("polarity_f*.pt"))
    if not ckpts:
        return [], 256

    models: list[torch.nn.Module] = []
    img_size = 256
    for cp in ckpts:
        data = torch.load(cp, map_location="cpu", weights_only=False)
        img_size = int(data.get("img_size", 256))
        m = build_polarity_resnet34(pretrained=False)
        m.load_state_dict(data["model_state_dict"], strict=True)
        del data
        m.to(device)
        m.eval()
        models.append(m)
    gc.collect()
    return models, img_size


def predict_polarity_probs(
    img_u8: np.ndarray,
    models: list[torch.nn.Module],
    device: torch.device,
    img_size: int = 256,
    use_hflip_tta: bool = True,
) -> float:
    """Return ensemble probability P(color_inverted | img_u8) in [0, 1]."""
    if not models:
        return 0.0
    rs = np.asarray(
        Image.fromarray(img_u8, mode="RGB").resize((img_size, img_size), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    t_orig = normalize_image_tensor(rs, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if use_hflip_tta:
        rs_f = np.ascontiguousarray(np.fliplr(rs))
        t_flip = normalize_image_tensor(rs_f, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        batch = torch.stack([t_orig, t_flip], dim=0).to(device, non_blocking=True)
    else:
        batch = t_orig.unsqueeze(0).to(device, non_blocking=True)

    probs: list[float] = []
    with torch.inference_mode():
        for m in models:
            logits = m(batch).view(-1)
            p = torch.sigmoid(logits).mean().item()
            probs.append(float(p))
    return float(np.mean(probs))


def _evaluate_polarity_val(
    model: nn.Module,
    val_items: list[tuple[np.ndarray, float]],
    device: torch.device,
    img_size: int = 256,
) -> tuple[float, list[float], list[float]]:
    model.eval()
    probs: list[float] = []
    labels: list[float] = []
    for arr, y in val_items:
        p = predict_polarity_probs(arr, [model], device, img_size=img_size, use_hflip_tta=True)
        probs.append(p)
        labels.append(float(y))
    auc = float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else 0.5
    return auc, probs, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Pure-Vision 5-Fold ResNet34 Color-Inversion Detector")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated fold indices to train")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--save-dir", type=str, default=str(cfg.MODELS_DIR / "polarity_resnet34"))
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet download (testing only)")
    args = parser.parse_args()

    seed_everything(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(cfg.FOLDS_PATH)
    cache_paths = build_or_load_panoptic_cache(folds_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)

    # Preload 256px normal RGB images for fast in-RAM polarity training (~58 MB total)
    rgb_by_id: dict[str, np.ndarray] = {}
    for iid in folds_df["image_id"].tolist():
        rgb, _, _ = load_cached_sample(cache_paths[iid])
        rgb_by_id[iid] = np.asarray(
            Image.fromarray(rgb, mode="RGB").resize((args.img_size, args.img_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    fold_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    oof_probs: list[float] = []
    oof_labels: list[float] = []
    fold_metrics: dict[str, Any] = {}

    for f in fold_list:
        seed_everything(cfg.SEED + f)
        tr_df = folds_df[folds_df["fold"] != f].reset_index(drop=True)
        va_df = folds_df[folds_df["fold"] == f].reset_index(drop=True)

        tr_imgs = [rgb_by_id[iid] for iid in tr_df["image_id"].tolist()]
        tr_ds = PolarityTrainDataset(tr_imgs, img_size=args.img_size, seed=cfg.SEED + f * 100)
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)

        # Deterministic strictly-in-fold V2 corrupted validation pairs: normal vs forced-inverted
        va_ids = va_df["image_id"].tolist()
        va_recipes = build_val_v2_recipes(va_ids, seed=cfg.SEED + 2026 + f)
        val_items: list[tuple[np.ndarray, float]] = []
        for idx, iid in enumerate(va_ids):
            rgb_full, pan_full, cat_full = load_cached_sample(cache_paths[iid])
            rcp_json, partner_id = va_recipes[iid]
            rcp = json.loads(rcp_json)
            partner_sample = load_cached_sample(cache_paths[partner_id]) if partner_id else None

            # Normal (non-inverted) V2 corrupted version
            rcp_norm = dict(rcp)
            if rcp_norm.get("color_mode") == "invert":
                rcp_norm["color_mode"] = "none"
            img_n, _, _ = apply_val_corruption_v2(
                rgb_full, pan_full, cat_full, json.dumps(rcp_norm), seed=cfg.SEED + f * 1000 + idx, partner_sample=partner_sample
            )
            val_items.append((img_n, 0.0))

            # Inverted V2 corrupted version
            rcp_inv = dict(rcp)
            rcp_inv["color_mode"] = "invert"
            img_i, _, _ = apply_val_corruption_v2(
                rgb_full, pan_full, cat_full, json.dumps(rcp_inv), seed=cfg.SEED + f * 1000 + idx, partner_sample=partner_sample
            )
            val_items.append((img_i, 1.0))

        model = build_polarity_resnet34(pretrained=(not args.no_pretrained)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        best_probs: list[float] = []
        best_labels: list[float] = []
        best_sd: dict[str, torch.Tensor] | None = None

        for ep in range(1, args.epochs + 1):
            model.train()
            tr_ds.set_epoch(ep)
            ep_loss = 0.0
            for xb, yb in tr_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item()) * len(yb)
            scheduler.step()

            if ep >= max(1, args.epochs // 2) or ep == args.epochs:
                auc, vp, vl = _evaluate_polarity_val(model, val_items, device, img_size=args.img_size)
                if auc >= best_auc:
                    best_auc = auc
                    best_probs = vp
                    best_labels = vl
                    best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        assert best_sd is not None
        ckpt_path = save_dir / f"polarity_f{f}.pt"
        torch.save(
            {
                "model_state_dict": best_sd,
                "arch": "resnet34",
                "img_size": int(args.img_size),
                "pretrained": not args.no_pretrained,
                "fold": int(f),
                "val_auc": float(best_auc),
                "pure_vision_verified": True,
            },
            ckpt_path,
        )

        vp_arr = np.asarray(best_probs)
        vl_arr = np.asarray(best_labels)
        pos = vl_arr > 0.5
        neg = ~pos
        th_stats = {}
        for th in (0.80, 0.85, 0.90, 0.95):
            tpr = float((vp_arr[pos] >= th).mean())
            fpr = float((vp_arr[neg] >= th).mean())
            th_stats[f"{th:.2f}"] = {"tpr": round(tpr, 4), "fpr": round(fpr, 4)}

        fold_metrics[str(f)] = {"auc": float(best_auc), "thresholds": th_stats}
        oof_probs.extend(best_probs)
        oof_labels.extend(best_labels)
        print(f"Polarity Fold {f} | Val-V2 AUC={best_auc:.5f} | th@0.90 TPR={th_stats['0.90']['tpr']:.3f} FPR={th_stats['0.90']['fpr']:.3f}", flush=True)
        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_auc = float(roc_auc_score(oof_labels, oof_probs)) if len(set(oof_labels)) > 1 else 0.5
    p_arr = np.asarray(oof_probs)
    l_arr = np.asarray(oof_labels)
    pos, neg = l_arr > 0.5, l_arr <= 0.5
    oof_th = {
        f"{th:.2f}": {"tpr": float((p_arr[pos] >= th).mean()), "fpr": float((p_arr[neg] >= th).mean())}
        for th in (0.80, 0.85, 0.90, 0.95)
    }
    report = {
        "oof_roc_auc": oof_auc,
        "n_eval_samples": len(oof_labels),
        "oof_thresholds": oof_th,
        "per_fold": fold_metrics,
    }
    with open(save_dir / "polarity_oof_metrics.json", "w") as jf:
        json.dump(report, jf, indent=2)
    print(f"\n[Polarity 5-Fold OOF] ROC-AUC={oof_auc:.5f} | th@0.90={oof_th['0.90']}", flush=True)


if __name__ == "__main__":
    main()
