"""Pure-Vision 4-Way Orientation Detector (0/90/180/270 deg) for Task 4 Blind Segmentation."""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
import gc
import json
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from shared.seeding import seed_everything
from task_4.src.corruptions import (
    apply_d4_transform,
    apply_photometric_degradations_v3,
    is_strictly_upright_gt,
)
from task_4.src.dataset import IMAGENET_MEAN, IMAGENET_STD, build_or_load_panoptic_cache, load_cached_sample
from task_4.src.restore import restore_image_conditional

# Under horizontal flip (np.fliplr), 90 deg CCW (k=1) and 90 deg CW (k=3) swap; 0 and 2 remain fixed.
ORIENT_HFLIP_PERM: tuple[int, int, int, int] = (0, 3, 2, 1)


def build_orientation_resnet34(pretrained: bool = True) -> nn.Module:
    """Pure-vision ResNet34 binary/4-way upright orientation classifier (0, 90, 180, 270 deg)."""
    import torchvision.models as tvm

    if pretrained:
        try:
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1
            model = tvm.resnet34(weights=weights)
        except Exception:
            model = tvm.resnet34(weights=None)
    else:
        model = tvm.resnet34(weights=None)
    in_feats = int(model.fc.in_features)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.20),
        nn.Linear(in_feats, 4),
    )
    return model


def _safe_torch_save(payload: Any, dst_path: Path) -> None:
    """Save checkpoint safely over flaky Drive FUSE mounts via /tmp staging + retry."""
    for attempt in range(3):
        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if str(dst_path).startswith("/content/drive"):
                fd, tmp_name = tempfile.mkstemp(prefix=f"{dst_path.stem}_", suffix=".pt", dir="/tmp")
                os.close(fd)
                tmp_p = Path(tmp_name)
                try:
                    torch.save(payload, tmp_p)
                    shutil.copyfile(tmp_p, dst_path)
                finally:
                    tmp_p.unlink(missing_ok=True)
            else:
                torch.save(payload, dst_path)
            return
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"[WARN] torch.save retry {attempt + 1}/2 for {dst_path}: {exc}", flush=True)
            time.sleep(1.5)


def _prep_orient_tensor(img_u8: np.ndarray, img_size: int = 256) -> torch.Tensor:
    """Resize square (neutralizing aspect shortcuts) and ImageNet-normalize into (3, S, S)."""
    if img_u8.shape[0] != img_size or img_u8.shape[1] != img_size:
        pil_im = Image.fromarray(img_u8).resize((img_size, img_size), Image.BILINEAR)
        arr = np.asarray(pil_im, dtype=np.float32) / 255.0
    else:
        arr = img_u8.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))


def rotate_proposals_back(
    cls_logits: np.ndarray,
    mask_probs: np.ndarray,
    restore_k: int,
) -> np.ndarray:
    """Rotate canonical-upright predicted (Q, hm, wm) masks back into original image coordinates."""
    del cls_logits  # Class logits are rotation-invariant
    k_inv = (4 - int(restore_k)) % 4
    if k_inv == 0 or mask_probs.size == 0:
        return mask_probs
    return np.ascontiguousarray(np.rot90(mask_probs, k=k_inv, axes=(1, 2)))


class OrientationTrainDataset(Dataset):
    """In-fold 4-way orientation dataset built strictly from verified-upright GT samples."""

    def __init__(
        self,
        image_ids: list[str],
        cache_paths: dict[str, Path],
        img_size: int = 256,
        is_train: bool = True,
        samples_per_epoch: int = 640,
        seed: int = cfg.SEED,
    ) -> None:
        self.image_ids = list(image_ids)
        self.cache_paths = cache_paths
        self.img_size = int(img_size)
        self.is_train = bool(is_train)
        self.samples_per_epoch = int(samples_per_epoch) if is_train else len(self.image_ids) * 4
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch if self.is_train else max(1, len(self.image_ids) * 4)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if not self.image_ids:
            return torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32), 0
        if not self.is_train:
            img_idx = (idx // 4) % len(self.image_ids)
            label_k = idx % 4
            iid = self.image_ids[img_idx]
            rng = np.random.default_rng(self.seed + idx)
            rgb, _, _ = load_cached_sample(self.cache_paths[iid])
            rs = np.asarray(
                Image.fromarray(rgb).resize((self.img_size, self.img_size), Image.BILINEAR),
                dtype=np.uint8,
            )
            if label_k != 0:
                rs, _ = apply_d4_transform(rs, None, label_k)
            if (idx // (len(self.image_ids) * 4)) % 2 == 1:
                rs = apply_photometric_degradations_v3(rs, rng, invert_prob=0.05, clean_prob=0.35)
                rs, _ = restore_image_conditional(rs, enable_denoise=False, enable_wb=True, enable_dark=True, invert_flag=False)
            return _prep_orient_tensor(rs, self.img_size), int(label_k)

        rng = np.random.default_rng(self.seed + self._epoch * 31_337 + idx)
        iid = self.image_ids[int(rng.integers(0, len(self.image_ids)))]
        rgb, _, _ = load_cached_sample(self.cache_paths[iid])
        h, w = rgb.shape[:2]

        # Random aspect crop [0.76..1.0] before rotation prevents ResNet from cheating on original aspect ratio
        cf_h = float(rng.uniform(0.76, 1.0))
        cf_w = float(rng.uniform(0.76, 1.0))
        ch = max(32, int(round(h * cf_h)))
        cw = max(32, int(round(w * cf_w)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        crop = rgb[y0 : y0 + ch, x0 : x0 + cw]

        rs = np.asarray(
            Image.fromarray(crop).resize((self.img_size, self.img_size), Image.BILINEAR),
            dtype=np.uint8,
        )
        # Apply horizontal flip BEFORE rotation (upright symmetry invariant to label)
        if float(rng.random()) < 0.50:
            rs = np.ascontiguousarray(np.fliplr(rs))

        # Apply photometric V3 degradations (+ optional zero-blur WB/Dark restore matching inference)
        if float(rng.random()) < 0.70:
            rs = apply_photometric_degradations_v3(rs, rng, invert_prob=0.05, clean_prob=0.15)
            if float(rng.random()) < 0.50:
                rs, _ = restore_image_conditional(
                    rs, enable_denoise=False, enable_wb=True, enable_dark=True, invert_flag=False
                )

        label_k = int(rng.integers(0, 4))
        if label_k != 0:
            rs, _ = apply_d4_transform(rs, None, label_k)
        return _prep_orient_tensor(rs, self.img_size), label_k


def filter_strictly_upright_ids(
    image_ids: list[str],
    cache_paths: dict[str, Path],
) -> list[str]:
    """Keep strictly upright images (Cat 2 reliably below Cat 4) without any rotation ambiguity."""
    kept: list[str] = []
    for iid in image_ids:
        _, pan, sid_cat = load_cached_sample(cache_paths[iid])
        if is_strictly_upright_gt(pan, sid_cat):
            kept.append(iid)
    return kept


def load_orientation_ensemble(
    ckpt_dir: Path | str,
    device: torch.device,
) -> tuple[list[nn.Module], int]:
    """Load all fold orientation ResNet34 pure state_dict checkpoints."""
    cdir = Path(ckpt_dir)
    if not cdir.is_dir():
        return [], 256
    ckpts = sorted(cdir.glob("orientation_f*.pt"))
    models: list[nn.Module] = []
    img_size = 256
    for cp in ckpts:
        d = torch.load(cp, map_location="cpu", weights_only=False)
        img_size = int(d.get("img_size", 256))
        m = build_orientation_resnet34(pretrained=False)
        m.load_state_dict(d["model_state_dict"], strict=True)
        m.to(device)
        m.eval()
        models.append(m)
    return models, img_size


@torch.inference_mode()
def predict_orientation_probs(
    img_u8: np.ndarray,
    models: list[nn.Module],
    device: torch.device,
    img_size: int = 256,
    use_hflip_tta: bool = True,
    wb_dark_restore: bool = True,
    invert_flag: bool = False,
) -> tuple[int, np.ndarray, float]:
    """Predict P(rot_k in {0,1,2,3}) via 2-view TTA (respecting hflip 1<->3 permutation) + ensemble average."""
    if not models:
        probs = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return 0, probs, 1.0

    work = img_u8
    if wb_dark_restore or invert_flag:
        h0, w0 = work.shape[:2]
        if max(h0, w0) > 512:
            sc = 512.0 / float(max(h0, w0))
            work = np.asarray(
                Image.fromarray(work).resize((max(32, int(round(w0 * sc))), max(32, int(round(h0 * sc)))), Image.BILINEAR),
                dtype=np.uint8,
            )
        work, _ = restore_image_conditional(
            work,
            enable_denoise=wb_dark_restore,
            enable_wb=wb_dark_restore,
            enable_dark=wb_dark_restore,
            invert_flag=invert_flag,
            denoise_mode="full",
        )

    t0 = _prep_orient_tensor(work, img_size=img_size)
    if use_hflip_tta:
        rs_flip = np.ascontiguousarray(
            np.fliplr(
                np.asarray(Image.fromarray(work).resize((img_size, img_size), Image.BILINEAR))
            )
        )
        t1 = _prep_orient_tensor(rs_flip, img_size=img_size)
        batch = torch.stack([t0, t1], dim=0).to(device, non_blocking=True)
    else:
        batch = t0.unsqueeze(0).to(device, non_blocking=True)

    prob_sum = np.zeros((4,), dtype=np.float64)
    for m in models:
        logits = m(batch)
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        if use_hflip_tta:
            p0 = p[0]
            p1_raw = p[1]
            p1_aligned = np.array(
                [p1_raw[ORIENT_HFLIP_PERM[c]] for c in range(4)], dtype=np.float64
            )
            prob_sum += 0.5 * (p0 + p1_aligned)
        else:
            prob_sum += p[0]
    probs = (prob_sum / float(len(models))).astype(np.float32)
    pred_cls = int(np.argmax(probs))
    return pred_cls, probs, float(probs[pred_cls])


def get_restore_rotation_k(
    img_u8: np.ndarray,
    models: list[nn.Module],
    device: torch.device,
    img_size: int = 256,
    thresh: float = 0.50,
    invert_flag: bool = False,
) -> tuple[int, float, int]:
    """Return (k_restore_to_upright, confidence, pred_rot_cls). k_restore == 0 when prob < thresh."""
    if not models:
        return 0, 1.0, 0
    pred_cls, _probs, conf = predict_orientation_probs(
        img_u8, models, device, img_size=img_size, use_hflip_tta=True, wb_dark_restore=True, invert_flag=invert_flag
    )
    if pred_cls != 0 and conf >= float(thresh):
        return (4 - pred_cls) % 4, conf, pred_cls
    return 0, conf, pred_cls


def get_orientation_decision(
    img_u8: np.ndarray,
    models: list[nn.Module],
    device: torch.device,
    img_size: int = 256,
    thresh: float = 0.50,
    tiebreak_low: float = 0.32,
    invert_flag: bool = False,
) -> tuple[int, float, int, int]:
    """Return (k_restore, conf, pred_cls, tiebreak_k).

    When orientation ResNet34 is confident (>= thresh), k_restore is applied directly and tiebreak_k == 0.
    When in the uncertain gray zone (e.g., rotated + heavy noise/blur), tiebreak_k gives the candidate
    non-zero rotation for pure-vision panoptic query-confidence verification.
    """
    if not models:
        return 0, 1.0, 0, 0
    pred_cls, probs, conf = predict_orientation_probs(
        img_u8, models, device, img_size=img_size, use_hflip_tta=True, wb_dark_restore=True, invert_flag=invert_flag
    )
    if pred_cls != 0 and conf >= float(thresh):
        return (4 - pred_cls) % 4, conf, pred_cls, 0
    # Check strongest non-upright rotation class for gray-zone tie-breaker
    non_up_cls = int(np.argmax(probs[1:])) + 1
    non_up_p = float(probs[non_up_cls])
    if non_up_p >= float(tiebreak_low) and float(probs[0]) < 0.62:
        return 0, conf, pred_cls, (4 - non_up_cls) % 4
    return 0, conf, pred_cls, 0


def score_panoptic_query_confidence(cls_logits: np.ndarray, top_k: int = 15) -> float:
    """Compute pure-vision mean top-K Thing query confidence for rotation tie-breaking."""
    if cls_logits.ndim != 2 or len(cls_logits) == 0:
        return 0.0
    c_f = cls_logits.astype(np.float32)
    s = c_f - np.max(c_f, axis=-1, keepdims=True)
    e = np.exp(s)
    pr = e / np.sum(e, axis=-1, keepdims=True)
    best_c = np.argmax(pr, axis=-1)
    best_s = np.max(pr, axis=-1)
    # Focus on Thing queries (Cat 2, 3, 4 -> idx 1, 2, 3) whose upright canonical appearance is strongest
    thing_scores = best_s[(best_c >= 1) & (best_c <= 3)]
    if len(thing_scores) == 0:
        fg_scores = best_s[best_c < 4]
        return float(np.mean(np.sort(fg_scores)[-min(top_k, len(fg_scores)) :])) if len(fg_scores) > 0 else 0.0
    k = min(int(top_k), len(thing_scores))
    top_s = np.sort(thing_scores)[-k:]
    # Mild bonus for having more confident objects (prevents 1 stray query beating 15 real chairs)
    coverage = min(1.0, float(len(thing_scores)) / float(max(1, top_k)))
    return float(np.mean(top_s) * (0.75 + 0.25 * coverage))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 5-Fold Pure-Vision ResNet34 4-Way Orientation Detector")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--cache-dir", type=str, default=str(cfg.ARTIFACTS_DIR / "cache_1280"))
    parser.add_argument("--save-dir", type=str, default=str(cfg.MODELS_DIR / "orientation_resnet34"))
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    seed_everything(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(cfg.FOLDS_PATH)
    all_cache = build_or_load_panoptic_cache(folds_df, cfg.TRAIN_ANN_PATH, args.cache_dir, max_side=1280)

    upright_ids_set = set(filter_strictly_upright_ids(folds_df["image_id"].tolist(), all_cache))
    print(f"Strictly upright GT pool for OrientationDetector: {len(upright_ids_set)}/{len(folds_df)}", flush=True)

    fold_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    oof_report: dict[str, Any] = {}

    for fold in fold_list:
        seed_everything(cfg.SEED + fold)
        tr_ids = [iid for iid in folds_df[folds_df["fold"] != fold]["image_id"].tolist() if iid in upright_ids_set]
        va_ids = [iid for iid in folds_df[folds_df["fold"] == fold]["image_id"].tolist() if iid in upright_ids_set]

        train_ds = OrientationTrainDataset(
            tr_ids, all_cache, img_size=args.img_size, is_train=True, samples_per_epoch=max(400, len(tr_ids) * 4), seed=cfg.SEED + fold * 97
        )
        val_ds = OrientationTrainDataset(
            va_ids, all_cache, img_size=args.img_size, is_train=False, seed=cfg.SEED + fold * 193
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = build_orientation_resnet34(pretrained=not args.no_pretrained).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-6)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        best_acc = -1.0
        best_sd: dict[str, torch.Tensor] | None = None
        for ep in range(1, args.epochs + 1):
            model.train()
            train_ds.set_epoch(ep)
            tr_loss = 0.0
            tr_n = 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(x)
                loss = crit(out, y)
                loss.backward()
                opt.step()
                tr_loss += float(loss.item()) * len(y)
                tr_n += len(y)
            sched.step()

            model.eval()
            correct = 0
            tot = 0
            with torch.inference_mode():
                for x, y in val_loader:
                    x = x.to(device, non_blocking=True)
                    preds = torch.argmax(model(x), dim=-1).cpu()
                    correct += int((preds == y).sum().item())
                    tot += len(y)
            val_acc = float(correct) / float(max(1, tot))
            if val_acc > best_acc:
                best_acc = val_acc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                print(
                    f"[Orient F{fold}] ep {ep:02d}/{args.epochs} | loss={tr_loss/max(1,tr_n):.4f} | val_4way_acc={val_acc:.4f} (best={best_acc:.4f})",
                    flush=True,
                )

        out_p = save_dir / f"orientation_f{fold}.pt"
        _safe_torch_save(
            {
                "model_state_dict": best_sd if best_sd is not None else model.state_dict(),
                "arch": "resnet34",
                "img_size": int(args.img_size),
                "fold": int(fold),
                "val_acc": float(best_acc),
                "n_train_upright": len(tr_ids),
                "n_val_upright": len(va_ids),
            },
            out_p,
        )
        oof_report[f"fold_{fold}"] = {"val_4way_acc": best_acc, "n_train": len(tr_ids), "n_val": len(va_ids)}
        del model, opt, sched, best_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_acc = float(np.mean([v["val_4way_acc"] for v in oof_report.values()])) if oof_report else 0.0
    oof_report["mean_4way_acc"] = mean_acc
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "orientation_cv_report.json", "w") as jf:
        json.dump(oof_report, jf, indent=2)
    print(f"Orientation training complete -> {save_dir} (mean_4way_acc={mean_acc:.4f})", flush=True)


if __name__ == "__main__":
    main()
