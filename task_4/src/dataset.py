"""Fast Cached Panoptic Dataset & Batch Collation for Task 4 (Raw PIL, No EXIF Transpose)."""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from task_4.src.corruptions import (
    _random_scale_and_crop,
    apply_cutmix_panoptic,
    apply_d4_transform,
    apply_elastic_or_affine_warp,
    apply_mosaic_2x2,
    apply_mosaic_2x2_v3,
    apply_photometric_degradations,
    apply_photometric_degradations_v2,
    apply_photometric_degradations_v3,
    apply_train_augmentation,
    apply_train_augmentation_v2,
    apply_train_augmentation_v3,
    canonicalize_upright_from_gt,
    resize_img_and_pan,
)
from task_4.src.metrics import segments_to_panoptic_map
from task_4.src.restore import restore_image_conditional

csv.field_size_limit(sys.maxsize)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def resolve_image_path(raw_path: str | Path, fallback_dir: Path, image_id: str | None = None) -> Path:
    """Resolve image path across local workspace and unpacked Colab/Kaggle environments."""
    p = Path(raw_path)
    if p.is_file():
        return p
    cand = fallback_dir / p.name
    if cand.is_file():
        return cand
    if image_id is not None:
        matches = list(fallback_dir.glob(f"{image_id}.*"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not resolve image file {raw_path} in {fallback_dir}")


def load_train_rgb_aligned(img_path: Path | str, exif_orientation: int | None = None) -> np.ndarray:
    """Load training/val RGB image via raw PIL and fix verified 180-deg pixel inversion on EXIF ori==6.

    CRITICAL: Do NOT use ImageOps.exif_transpose (causes 25/25 dimension/mask corruption),
    and NEVER apply this helper to test images (which have 0 EXIF and match raw pixels).
    """
    with Image.open(img_path) as im:
        if exif_orientation is None:
            ex = im.getexif()
            ori = int(ex.get(274, -1)) if ex else -1
        else:
            ori = int(exif_orientation)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if ori == 6:
        rgb = np.ascontiguousarray(np.rot90(rgb, 2))
    return rgb


def build_or_load_panoptic_cache(
    folds_df: pd.DataFrame,
    ann_path: Path | str,
    cache_dir: Path | str,
    max_side: int = 1280,
    images_dir: Path | None = None,
) -> dict[str, Path]:
    """Stream raw images and RLE annotations into compact cached .npz files (max side <= max_side)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_dir = images_dir if images_dir is not None else cfg.TRAIN_IMAGES_DIR

    ori_by_id: dict[str, int] = {}
    if "exif_orientation" in folds_df.columns:
        for _, row in folds_df.iterrows():
            ori_by_id[str(row["image_id"])] = int(row["exif_orientation"])

    needed_ids: set[str] = set()
    cache_paths: dict[str, Path] = {}
    for iid in folds_df["image_id"].tolist():
        p = cache_dir / f"{iid}.npz"
        cache_paths[iid] = p
        valid_cache = False
        if p.is_file() and p.stat().st_size > 0 and zipfile.is_zipfile(p):
            if ori_by_id.get(iid) == 6:
                with zipfile.ZipFile(p, "r") as zf:
                    valid_cache = "exif6_fixed.npy" in zf.namelist()
            else:
                valid_cache = True
        if not valid_cache:
            if p.is_file():
                p.unlink()
            needed_ids.add(iid)

    for tmp_f in cache_dir.glob("*.tmp.npz"):
        tmp_f.unlink(missing_ok=True)

    if not needed_ids:
        print(f"Panoptic cache ready: {len(cache_paths)} files in {cache_dir}", flush=True)
        return cache_paths

    print(f"Building panoptic cache for {len(needed_ids)}/{len(cache_paths)} images -> {cache_dir}", flush=True)
    ann_lookup: dict[str, list[dict[str, Any]]] = {}
    with open(ann_path, "r") as f:
        for row in csv.DictReader(f):
            iid = row[cfg.ID_COL]
            if iid in needed_ids:
                ann_lookup[iid] = json.loads(row[cfg.TARGET_COL])

    built = 0
    for _, row in folds_df.iterrows():
        iid = str(row["image_id"])
        if iid not in needed_ids:
            continue
        img_path = resolve_image_path(row["path"], img_dir, image_id=iid)
        ori_val = ori_by_id.get(iid)
        rgb = load_train_rgb_aligned(img_path, exif_orientation=ori_val)

        h, w = rgb.shape[:2]
        segs = ann_lookup[iid]
        pan_map, seg_id_to_cat = segments_to_panoptic_map(segs, h, w, check_overlap=True)

        cur_max = max(h, w)
        if cur_max > max_side:
            scale = float(max_side) / float(cur_max)
            nh = max(32, int(round(h * scale)))
            nw = max(32, int(round(w * scale)))
            rgb, pan_rs = resize_img_and_pan(rgb, pan_map, nh, nw)
            assert pan_rs is not None
            pan_map = pan_rs

        assert int(pan_map.max()) <= 65535, f"Too many segment IDs for uint16 in {iid}"
        present_ids = [int(x) for x in np.unique(pan_map).tolist() if x > 0]
        seg_ids = np.array(present_ids, dtype=np.int32)
        seg_cats = np.array([seg_id_to_cat[s] for s in present_ids], dtype=np.int32)

        tmp_path = cache_dir / f"{iid}.tmp.npz"
        np.savez_compressed(
            tmp_path,
            rgb=rgb,
            pan=pan_map.astype(np.uint16),
            seg_ids=seg_ids,
            seg_cats=seg_cats,
            exif6_fixed=np.int8(1 if ori_val == 6 else 0),
        )
        os.replace(tmp_path, cache_paths[iid])
        built += 1
        del rgb, pan_map
        if built % 25 == 0 or built == len(needed_ids):
            print(f"  Cached {built}/{len(needed_ids)} images...", flush=True)
        if built % 50 == 0:
            gc.collect()

    gc.collect()
    return cache_paths


def load_pseudo_cache_dir(pseudo_dir: Path | str | None) -> dict[str, Path]:
    """Discover valid cached .npz pseudo-labeled test files from a directory."""
    if not pseudo_dir:
        return {}
    pdir = Path(pseudo_dir)
    if not pdir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(pdir.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        if p.stat().st_size > 0 and zipfile.is_zipfile(p):
            out[p.stem] = p
    return out


def normalize_image_tensor(
    img_u8: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> torch.Tensor:
    """Convert HWC uint8 RGB image into normalized CHW float32 tensor."""
    chw = np.transpose(img_u8.astype(np.float32) / 255.0, (2, 0, 1))
    norm = (chw - mean) / std
    return torch.from_numpy(np.ascontiguousarray(norm))


def load_cached_sample(npz_path: Path) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Load cached (rgb uint8, pan int32, seg_id_to_cat) from .npz."""
    with np.load(npz_path) as data:
        rgb = data["rgb"].copy()
        pan = data["pan"].astype(np.int32)
        sids = data["seg_ids"].tolist()
        scats = data["seg_cats"].tolist()
    return rgb, pan, {int(s): int(c) for s, c in zip(sids, scats)}


class Task4PanopticDataset(Dataset):
    """Cached Panoptic Segmentation Dataset supporting V1/V2 augmentations, restoration, and pseudo-labeling."""

    def __init__(
        self,
        folds_df: pd.DataFrame,
        cache_paths: dict[str, Path],
        train_size: int = 768,
        is_train: bool = True,
        aug_strength: str = "strong",
        aug_version: str = "v1",
        mosaic_prob: float = 0.20,
        cutmix_prob: float = 0.0,
        use_restore: bool = False,
        pseudo_cache_paths: dict[str, Path] | None = None,
        pseudo_ratio: float = 0.0,
        max_instances: int = 240,
        seed: int = cfg.SEED,
        img_mean: list[float] | np.ndarray | None = None,
        img_std: list[float] | np.ndarray | None = None,
        canonical_upright: bool = False,
        v3_rot_prob: float = 0.20,
        v3_clean_prob: float = 0.25,
    ) -> None:
        self.df = folds_df.reset_index(drop=True)
        self.image_ids = self.df["image_id"].tolist()
        self.cache_paths = cache_paths
        self.train_size = int(train_size)
        self.is_train = bool(is_train)
        self.aug_strength = str(aug_strength)
        self.aug_version = str(aug_version)
        self.mosaic_prob = float(mosaic_prob) if (is_train and aug_strength == "strong") else 0.0
        self.cutmix_prob = float(cutmix_prob) if (is_train and aug_strength == "strong") else 0.0
        self.use_restore = bool(use_restore)
        self.max_instances = int(max_instances)
        self.seed = int(seed)
        self.canonical_upright = bool(canonical_upright)
        self.v3_rot_prob = float(v3_rot_prob)
        self.v3_clean_prob = float(v3_clean_prob)
        self._epoch = 0

        self.mean = (
            np.asarray(img_mean, dtype=np.float32).reshape(3, 1, 1)
            if img_mean is not None
            else IMAGENET_MEAN
        )
        self.std = (
            np.asarray(img_std, dtype=np.float32).reshape(3, 1, 1)
            if img_std is not None
            else IMAGENET_STD
        )

        self.pseudo_cache_paths = dict(pseudo_cache_paths) if pseudo_cache_paths else {}
        self.pseudo_ids = sorted(self.pseudo_cache_paths.keys())
        self.pseudo_ratio = float(pseudo_ratio) if (is_train and self.pseudo_ids) else 0.0
        self.n_pseudo_per_epoch = (
            int(round(len(self.image_ids) * self.pseudo_ratio))
            if (is_train and self.pseudo_ids and self.pseudo_ratio > 0.0)
            else 0
        )
        self._active_entries: list[tuple[str, Path, bool]] = []
        self._rebuild_active_entries()

    def _rebuild_active_entries(self) -> None:
        entries: list[tuple[str, Path, bool]] = [
            (iid, self.cache_paths[iid], False) for iid in self.image_ids
        ]
        if self.n_pseudo_per_epoch > 0 and self.pseudo_ids:
            rng = np.random.default_rng(self.seed + self._epoch * 7919 + 17)
            replace = self.n_pseudo_per_epoch > len(self.pseudo_ids)
            chosen_idx = rng.choice(len(self.pseudo_ids), size=self.n_pseudo_per_epoch, replace=replace)
            for j in chosen_idx.tolist():
                pid = self.pseudo_ids[int(j)]
                entries.append((pid, self.pseudo_cache_paths[pid], True))
        self._active_entries = entries

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._rebuild_active_entries()

    def __len__(self) -> int:
        return len(self._active_entries)

    def _extract_targets(
        self,
        pan_map: np.ndarray,
        seg_id_to_cat: dict[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert pan_map into (M, H, W) binary masks and (M,) 0-indexed class labels."""
        h, w = pan_map.shape
        uniq_ids, counts = np.unique(pan_map, return_counts=True)
        candidates: list[tuple[int, int, int]] = []
        for sid, area in zip(uniq_ids.tolist(), counts.tolist()):
            if sid == 0 or area <= 0:
                continue
            cid = seg_id_to_cat.get(int(sid))
            if cid is None:
                continue
            candidates.append((int(sid), int(cid), int(area)))

        if not candidates:
            return (
                torch.zeros((0, h, w), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            )

        if len(candidates) > self.max_instances:
            candidates.sort(key=lambda t: (t[1] in (1, 3), t[2]), reverse=True)
            candidates = candidates[: self.max_instances]

        masks = np.empty((len(candidates), h, w), dtype=np.float32)
        labels = np.empty((len(candidates),), dtype=np.int64)
        for i, (sid, cid, _) in enumerate(candidates):
            masks[i] = (pan_map == sid).astype(np.float32)
            labels[i] = cid - 1

        return torch.from_numpy(masks), torch.from_numpy(labels)

    def _apply_photo(self, img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.aug_version == "v3":
            inv_p = 0.03 if self.use_restore else 0.06
            return apply_photometric_degradations_v3(
                img_u8, rng, invert_prob=inv_p, clean_prob=self.v3_clean_prob
            )
        if self.aug_version == "v2":
            inv_p = 0.04 if self.use_restore else 0.09
            return apply_photometric_degradations_v2(img_u8, rng, invert_prob=inv_p)
        return apply_photometric_degradations(img_u8, rng)

    def _load_sample_for_train(self, path: Path) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        rgb, pan, seg_id_to_cat = load_cached_sample(path)
        if self.canonical_upright:
            rgb, pan, _ = canonicalize_upright_from_gt(rgb, pan, seg_id_to_cat)
        return rgb, pan, seg_id_to_cat

    def __getitem__(self, idx: int) -> dict[str, Any]:
        iid, npz_path, is_pseudo = self._active_entries[idx]
        if not self.is_train:
            rgb, pan, seg_id_to_cat = load_cached_sample(npz_path)
            if self.use_restore:
                rgb, _ = restore_image_conditional(rgb, invert_flag=False)
            mask_labels, class_labels = self._extract_targets(pan, seg_id_to_cat)
            return {
                "pixel_values": normalize_image_tensor(rgb, mean=self.mean, std=self.std),
                "mask_labels": mask_labels,
                "class_labels": class_labels,
                "image_id": iid,
            }

        rng = np.random.default_rng(self.seed + self._epoch * 100_003 + idx)

        if is_pseudo:
            # Pseudo-labeled test images already contain real test corruptions; apply geometry + mild jitter only
            rgb, pan, seg_id_to_cat = load_cached_sample(npz_path)
            img_aug, pan_aug = _random_scale_and_crop(
                rgb,
                pan,
                self.train_size,
                rng,
                scale_range=(0.75, 1.35) if self.aug_version == "v3" else (0.65, 1.35),
                cover_crop=(self.aug_version == "v3"),
            )
            if float(rng.random()) < 0.50:
                img_aug, pan_opt = apply_d4_transform(img_aug, pan_aug, 4)
                assert pan_opt is not None
                pan_aug = pan_opt
            p_rot = self.v3_rot_prob if self.aug_version == "v3" else 0.25
            if float(rng.random()) < p_rot:
                k = int(rng.choice([1, 2, 3]))
                img_aug, pan_opt = apply_d4_transform(img_aug, pan_aug, k)
                assert pan_opt is not None
                pan_aug = pan_opt
            if float(rng.random()) < 0.10:
                img_aug, pan_opt = apply_elastic_or_affine_warp(img_aug, pan_aug, rng, mode="auto")
                assert pan_opt is not None
                pan_aug = pan_opt
            if int(pan_aug.max()) == 0 and int(pan.max()) > 0:
                img_aug, pan_opt = resize_img_and_pan(rgb, pan, self.train_size, self.train_size)
                assert pan_opt is not None
                pan_aug = pan_opt
        else:
            u = float(rng.random())
            if self.mosaic_prob > 0.0 and len(self.image_ids) >= 4 and u < self.mosaic_prob:
                other_idx = rng.choice(len(self.image_ids), size=3, replace=False).tolist()
                base_sample = self._load_sample_for_train(npz_path)
                others = [self._load_sample_for_train(self.cache_paths[self.image_ids[j]]) for j in other_idx]
                if self.aug_version == "v3":
                    img_aug, pan_aug, seg_id_to_cat = apply_mosaic_2x2_v3(
                        [base_sample] + others, self.train_size, rng, invert_prob=0.04 if self.use_restore else 0.06
                    )
                else:
                    img_aug, pan_aug, seg_id_to_cat = apply_mosaic_2x2([base_sample] + others, self.train_size, rng)
                    if float(rng.random()) < 0.50:
                        img_aug, pan_opt = apply_d4_transform(img_aug, pan_aug, 4)
                        assert pan_opt is not None
                        pan_aug = pan_opt
                    if int(pan_aug.max()) == 0 and int(base_sample[1].max()) > 0:
                        img_aug, pan_opt = resize_img_and_pan(
                            base_sample[0], base_sample[1], self.train_size, self.train_size
                        )
                        assert pan_opt is not None
                        pan_aug = pan_opt
                        seg_id_to_cat = base_sample[2]
                    img_aug = self._apply_photo(img_aug, rng)
            elif self.cutmix_prob > 0.0 and len(self.image_ids) >= 2 and u < (self.mosaic_prob + self.cutmix_prob):
                n_paste = 1 if float(rng.random()) < 0.70 else 2
                other_idx = rng.choice(len(self.image_ids), size=n_paste, replace=(len(self.image_ids) < n_paste)).tolist()
                base_sample = self._load_sample_for_train(npz_path)
                paste_samples = [self._load_sample_for_train(self.cache_paths[self.image_ids[j]]) for j in other_idx]
                img_aug, pan_aug, seg_id_to_cat = apply_cutmix_panoptic(
                    base_sample,
                    paste_samples,
                    target_size=self.train_size,
                    rng=rng,
                    cover_crop=(self.aug_version == "v3"),
                    per_patch_photo=(self.aug_version == "v3"),
                )
                if float(rng.random()) < 0.50:
                    img_aug, pan_opt = apply_d4_transform(img_aug, pan_aug, 4)
                    assert pan_opt is not None
                    pan_aug = pan_opt
                if self.aug_version in ("v2", "v3") and float(rng.random()) < 0.15:
                    img_aug, pan_opt = apply_elastic_or_affine_warp(img_aug, pan_aug, rng, mode="auto")
                    assert pan_opt is not None
                    pan_aug = pan_opt
                if int(pan_aug.max()) == 0 and int(base_sample[1].max()) > 0:
                    img_aug, pan_opt = resize_img_and_pan(
                        base_sample[0], base_sample[1], self.train_size, self.train_size
                    )
                    assert pan_opt is not None
                    pan_aug = pan_opt
                    seg_id_to_cat = base_sample[2]
                img_aug = self._apply_photo(img_aug, rng)
            else:
                rgb, pan, seg_id_to_cat = self._load_sample_for_train(npz_path)
                if self.aug_version == "v3":
                    img_aug, pan_aug = apply_train_augmentation_v3(
                        rgb,
                        pan,
                        self.train_size,
                        rng,
                        aug_strength=self.aug_strength,
                        rot_prob=self.v3_rot_prob,
                        clean_prob=0.0,
                        invert_prob=0.0,
                    )
                    if self.aug_strength != "light":
                        img_aug = self._apply_photo(img_aug, rng)
                elif self.aug_version == "v2":
                    img_aug, pan_aug = apply_train_augmentation_v2(
                        rgb, pan, self.train_size, rng, aug_strength=self.aug_strength, apply_photometric=False
                    )
                    if self.aug_strength != "light":
                        img_aug = self._apply_photo(img_aug, rng)
                else:
                    img_aug, pan_aug = apply_train_augmentation(
                        rgb, pan, self.train_size, rng, aug_strength=self.aug_strength
                    )
                if int(pan_aug.max()) == 0 and int(pan.max()) > 0:
                    img_aug, pan_opt = resize_img_and_pan(rgb, pan, self.train_size, self.train_size)
                    assert pan_opt is not None
                    pan_aug = pan_opt

        if self.use_restore:
            img_aug, _ = restore_image_conditional(img_aug, invert_flag=False)

        mask_labels, class_labels = self._extract_targets(pan_aug, seg_id_to_cat)
        return {
            "pixel_values": normalize_image_tensor(img_aug, mean=self.mean, std=self.std),
            "mask_labels": mask_labels,
            "class_labels": class_labels,
            "image_id": iid,
        }


def collate_panoptic_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-instance panoptic targets with stacked pixel tensors."""
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
    }
