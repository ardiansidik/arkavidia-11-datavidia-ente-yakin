"""Deterministic Test-Matched Corruptions (Val-Corrupted V1 & V2) and Pure-NumPy/SciPy Train Augmentations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates, rotate
from scipy.signal import fftconvolve

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg


def resize_img_and_pan(
    img_u8: np.ndarray,
    pan_map: np.ndarray | None,
    new_h: int,
    new_w: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resize RGB image (BILINEAR) and integer panoptic map (exact nearest-neighbor indexing)."""
    h, w = img_u8.shape[:2]
    if (h, w) == (new_h, new_w):
        return img_u8, pan_map
    pil_im = Image.fromarray(img_u8, mode="RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
    out_img = np.asarray(pil_im, dtype=np.uint8)
    if pan_map is None:
        return out_img, None
    yi = (np.arange(new_h, dtype=np.int64) * h) // new_h
    xi = (np.arange(new_w, dtype=np.int64) * w) // new_w
    out_pan = pan_map[np.ix_(yi, xi)].copy()
    return out_img, out_pan


def apply_d4_transform(
    img_u8: np.ndarray,
    pan_map: np.ndarray | None,
    d4_code: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply one of 8 dihedral (D4) symmetries identically to RGB image and panoptic map."""
    code = int(d4_code) % 8
    if code == 0:
        return img_u8, pan_map
    k = code % 4
    flipped = code >= 4

    out_img = np.fliplr(img_u8) if flipped else img_u8
    if k > 0:
        out_img = np.rot90(out_img, k=k, axes=(0, 1))
    out_img = np.ascontiguousarray(out_img)

    if pan_map is None:
        return out_img, None
    out_pan = np.fliplr(pan_map) if flipped else pan_map
    if k > 0:
        out_pan = np.rot90(out_pan, k=k, axes=(0, 1))
    out_pan = np.ascontiguousarray(out_pan)
    return out_img, out_pan


def apply_rgb_gaussian_noise(
    img_u8: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add independent per-channel Gaussian RGB noise."""
    if sigma <= 0.0:
        return img_u8
    out = np.empty_like(img_u8)
    for c in range(3):
        noise = rng.normal(0.0, sigma, size=img_u8.shape[:2]).astype(np.float32)
        ch = img_u8[:, :, c].astype(np.float32) + noise
        out[:, :, c] = np.clip(np.rint(ch), 0.0, 255.0).astype(np.uint8)
    return out


def apply_gaussian_blur(img_u8: np.ndarray, sigma: float) -> np.ndarray:
    """Apply fast C-compiled PIL Gaussian blur."""
    if sigma <= 0.0:
        return img_u8
    pil_im = Image.fromarray(img_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=float(sigma)))
    return np.asarray(pil_im, dtype=np.uint8)


def apply_motion_blur(img_u8: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply directional linear motion blur using a rotated 2D line kernel via FFT convolution."""
    k = int(ksize)
    if k <= 1:
        return img_u8
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    kernel = rotate(kernel, angle=float(angle_deg), reshape=False, order=1, mode="constant", cval=0.0)
    kernel = np.maximum(kernel, 0.0)
    ksum = float(kernel.sum())
    if ksum <= 1e-6:
        kernel[k // 2, k // 2] = 1.0
    else:
        kernel /= ksum

    pad = k // 2
    out = np.empty_like(img_u8)
    for c in range(3):
        ch_pad = np.pad(img_u8[:, :, c].astype(np.float32), pad_width=pad, mode="edge")
        conv = fftconvolve(ch_pad, kernel, mode="valid")
        out[:, :, c] = np.clip(np.rint(conv), 0.0, 255.0).astype(np.uint8)
    return out


def apply_photometric_shift(
    img_u8: np.ndarray,
    luma_scale: float = 1.0,
    contrast_scale: float = 1.0,
    tint_rgb: tuple[int, int, int] | list[int] = (0, 0, 0),
    invert: bool = False,
    to_gray: bool = False,
) -> np.ndarray:
    """Apply inversion, contrast scaling, luma scaling, additive RGB tint cast, and optional grayscale."""
    out = np.empty_like(img_u8)
    means = [float(img_u8[:, :, c].mean()) for c in range(3)]
    for c in range(3):
        ch = img_u8[:, :, c].astype(np.float32)
        m = means[c]
        if invert:
            ch = 255.0 - ch
            m = 255.0 - m
        if contrast_scale != 1.0:
            ch = (ch - m) * float(contrast_scale) + m
        if luma_scale != 1.0:
            ch = ch * float(luma_scale)
        if tint_rgb[c] != 0:
            ch = ch + float(tint_rgb[c])
        out[:, :, c] = np.clip(np.rint(ch), 0.0, 255.0).astype(np.uint8)

    if to_gray:
        g = (
            0.299 * out[:, :, 0].astype(np.float32)
            + 0.587 * out[:, :, 1].astype(np.float32)
            + 0.114 * out[:, :, 2].astype(np.float32)
        )
        gu8 = np.clip(np.rint(g), 0.0, 255.0).astype(np.uint8)
        out[:, :, 0] = gu8
        out[:, :, 1] = gu8
        out[:, :, 2] = gu8
    return out


def apply_multiplicative_color_filter(
    img_u8: np.ndarray,
    channel_gains: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
    luma_scale: float = 1.0,
    contrast_scale: float = 1.0,
    invert: bool = False,
    to_gray: bool = False,
) -> np.ndarray:
    """Apply realistic multiplicative color filter (Green/Amber/Cyan), luma scaling, contrast, and invert."""
    out = np.empty_like(img_u8)
    means = [float(img_u8[:, :, c].mean()) for c in range(3)]
    for c in range(3):
        ch = img_u8[:, :, c].astype(np.float32)
        m = means[c]
        if invert:
            ch = 255.0 - ch
            m = 255.0 - m
        if contrast_scale != 1.0:
            ch = (ch - m) * float(contrast_scale) + m
        gain = float(channel_gains[c]) * float(luma_scale)
        if gain != 1.0:
            ch = ch * gain
        out[:, :, c] = np.clip(np.rint(ch), 0.0, 255.0).astype(np.uint8)

    if to_gray:
        g = (
            0.299 * out[:, :, 0].astype(np.float32)
            + 0.587 * out[:, :, 1].astype(np.float32)
            + 0.114 * out[:, :, 2].astype(np.float32)
        )
        gu8 = np.clip(np.rint(g), 0.0, 255.0).astype(np.uint8)
        out[:, :, 0] = gu8
        out[:, :, 1] = gu8
        out[:, :, 2] = gu8
    return out


def _sample_color_filter_gains(rng: np.random.Generator) -> list[float]:
    """Sample test-matched multiplicative RGB channel gains (green, amber, cyan, magenta, or strong cast)."""
    kind = int(rng.integers(0, 4))
    if kind == 0:
        # Green night / lab tint
        gains = [float(rng.uniform(0.32, 0.65)), float(rng.uniform(0.92, 1.15)), float(rng.uniform(0.32, 0.65))]
    elif kind == 1:
        # Warm / red-amber filter
        gains = [float(rng.uniform(0.95, 1.25)), float(rng.uniform(0.42, 0.72)), float(rng.uniform(0.22, 0.48))]
    elif kind == 2:
        # Cool blue / cyan tint
        gains = [float(rng.uniform(0.28, 0.58)), float(rng.uniform(0.72, 0.98)), float(rng.uniform(0.95, 1.20))]
    else:
        # Unbalanced 3-channel random multiplicative cast
        gains = [float(rng.uniform(0.35, 1.20)) for _ in range(3)]
        dom = int(rng.integers(0, 3))
        sub = (dom + int(rng.integers(1, 3))) % 3
        gains[dom] = float(rng.uniform(0.95, 1.20))
        gains[sub] = float(rng.uniform(0.25, 0.55))
    return [round(g, 4) for g in gains]


def apply_local_blur_or_blob(
    img_u8: np.ndarray,
    rng: np.random.Generator,
    mode: str = "auto",
) -> np.ndarray:
    """Apply localized circular blur spots, dark smudge blob occlusion, or heavy corner vignette."""
    h, w = img_u8.shape[:2]
    if min(h, w) < 16:
        return img_u8

    chosen = mode
    if chosen == "auto":
        r = float(rng.random())
        if r < 0.40:
            chosen = "blur_spot"
        elif r < 0.75:
            chosen = "dark_blob"
        else:
            chosen = "vignette"

    yy, xx = np.ogrid[:h, :w]
    arr = img_u8.astype(np.float32)

    if chosen == "blur_spot":
        blur_sig = float(rng.uniform(4.0, 8.5))
        blurred = apply_gaussian_blur(img_u8, blur_sig).astype(np.float32)
        n_spots = int(rng.choice([1, 1, 2]))
        alpha = np.zeros((h, w), dtype=np.float32)
        for _ in range(n_spots):
            cy = float(rng.uniform(0.18 * h, 0.82 * h))
            cx = float(rng.uniform(0.18 * w, 0.82 * w))
            rad = float(rng.uniform(0.11, 0.24) * min(h, w))
            dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
            w_spot = np.clip(1.0 - (dist / max(1.0, rad)) ** 2, 0.0, 1.0)
            alpha = np.maximum(alpha, w_spot)
        out = blurred * alpha[:, :, None] + arr * (1.0 - alpha[:, :, None])
        return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)

    if chosen == "dark_blob":
        cy = float(rng.uniform(0.22 * h, 0.78 * h))
        cx = float(rng.uniform(0.22 * w, 0.78 * w))
        rad = float(rng.uniform(0.15, 0.30) * min(h, w))
        att = float(rng.uniform(0.10, 0.42))
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        feather = np.clip(1.0 - (dist / max(1.0, rad)) ** 2, 0.0, 1.0)
        blurred = apply_gaussian_blur(img_u8, 2.5).astype(np.float32)
        mixed = blurred * feather[:, :, None] + arr * (1.0 - feather[:, :, None])
        gain = 1.0 - (1.0 - att) * feather[:, :, None]
        out = mixed * gain
        return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)

    # Radial vignette
    cy, cx = 0.5 * h, 0.5 * w
    max_r = float(np.hypot(cy, cx)) + 1e-6
    r_norm = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max_r
    strength = float(rng.uniform(0.38, 0.70))
    vig = np.clip(1.0 - strength * (r_norm ** 2), 0.15, 1.0).astype(np.float32)
    out = arr * vig[:, :, None]
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def apply_elastic_or_affine_warp(
    img_u8: np.ndarray,
    pan_map: np.ndarray | None,
    rng: np.random.Generator,
    mode: str = "auto",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply smooth sine-wave elastic warping or mild affine perspective/rotation preserving panoptic map."""
    h, w = img_u8.shape[:2]
    if min(h, w) < 16:
        return img_u8, pan_map

    chosen = mode
    if chosen == "auto":
        chosen = "wave" if float(rng.random()) < 0.55 else "affine"

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )

    if chosen == "wave":
        scale = float(min(h, w)) / 640.0
        amp_y = float(rng.uniform(3.5, 11.0)) * scale
        amp_x = float(rng.uniform(3.5, 11.0)) * scale
        freq_y = float(rng.uniform(1.0, 2.5))
        freq_x = float(rng.uniform(1.0, 2.5))
        ph_y = float(rng.uniform(0.0, 2.0 * np.pi))
        ph_x = float(rng.uniform(0.0, 2.0 * np.pi))
        src_y = yy + amp_y * np.sin((2.0 * np.pi * freq_y / max(1.0, float(w))) * xx + ph_y)
        src_x = xx + amp_x * np.sin((2.0 * np.pi * freq_x / max(1.0, float(h))) * yy + ph_x)
        rgb_mode = "nearest"
        pan_mode = "nearest"
    else:
        angle = float(rng.uniform(-9.0, 9.0)) * (np.pi / 180.0)
        sx = float(rng.uniform(0.92, 1.08))
        sy = float(rng.uniform(0.92, 1.08))
        shx = float(rng.uniform(-0.07, 0.07))
        shy = float(rng.uniform(-0.07, 0.07))
        tx = float(rng.uniform(-0.04, 0.04) * w)
        ty = float(rng.uniform(-0.04, 0.04) * h)
        cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
        dy = yy - cy - ty
        dx = xx - cx - tx
        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        # Inverse rotate + shear + scale
        rx = cos_a * dx + sin_a * dy
        ry = -sin_a * dx + cos_a * dy
        src_x = (rx + shx * ry) / sx + cx
        src_y = (shy * rx + ry) / sy + cy
        rgb_mode = "constant"
        pan_mode = "constant"

    coords = np.stack([src_y, src_x], axis=0)
    out_img = np.empty_like(img_u8)
    for c in range(3):
        warped_c = map_coordinates(
            img_u8[:, :, c].astype(np.float32),
            coords,
            order=1,
            mode=rgb_mode,
            cval=0.0,
            prefilter=False,
        )
        out_img[:, :, c] = np.clip(np.rint(warped_c), 0.0, 255.0).astype(np.uint8)

    if pan_map is None:
        return out_img, None
    out_pan = map_coordinates(
        pan_map.astype(np.int32),
        coords,
        order=0,
        mode=pan_mode,
        cval=0,
        prefilter=False,
    ).astype(pan_map.dtype)
    return out_img, out_pan


def apply_cutmix_panoptic(
    base_sample: tuple[np.ndarray, np.ndarray, dict[int, int]],
    paste_samples: list[tuple[np.ndarray, np.ndarray, dict[int, int]]],
    target_size: int | None,
    rng: np.random.Generator,
    cover_crop: bool = False,
    per_patch_photo: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Paste 1-2 donor rectangles onto a base panoptic image, unifying Stuff (Cat 1) with zero ID collision."""
    base_img, base_pan, base_cat = base_sample
    if target_size is not None:
        out_img, out_pan_opt = _random_scale_and_crop(
            base_img, base_pan, int(target_size), rng, scale_range=(0.75, 1.25), cover_crop=cover_crop
        )
        work_pan_raw = out_pan_opt
    else:
        out_img = base_img.copy()
        work_pan_raw = base_pan.copy()

    h, w = out_img.shape[:2]
    work_pan = np.zeros((h, w), dtype=np.int32)
    seg_cat: dict[int, int] = {}
    orig_thing_areas: dict[int, int] = {}
    next_id = 2  # ID 1 reserved strictly for unified Stuff (Cat 1)

    uniq_base, cnt_base = np.unique(work_pan_raw, return_counts=True)
    for sid, cnt in zip(uniq_base.tolist(), cnt_base.tolist()):
        if sid == 0 or cnt <= 0:
            continue
        cid = base_cat.get(int(sid))
        if cid is None:
            continue
        mask = work_pan_raw == sid
        if cid in cfg.STUFF_CLASSES:
            work_pan[mask] = 1
            seg_cat[1] = int(cid)
        else:
            work_pan[mask] = next_id
            seg_cat[next_id] = int(cid)
            orig_thing_areas[next_id] = int(cnt)
            next_id += 1

    # Overlay 1-2 donor rectangular patches
    for p_img, p_pan, p_cat in paste_samples[:2]:
        if min(h, w) < 32:
            break
        ph = int(rng.integers(max(16, int(0.24 * h)), max(17, int(0.56 * h)) + 1))
        pw = int(rng.integers(max(16, int(0.24 * w)), max(17, int(0.56 * w)) + 1))
        ph = min(ph, h - 2)
        pw = min(pw, w - 2)
        if ph <= 8 or pw <= 8:
            continue

        d_img, d_pan_opt = (p_img, p_pan)
        if float(rng.random()) < 0.5:
            d4 = int(rng.choice([2, 4]))
            d_img, d_pan_opt = apply_d4_transform(p_img, p_pan, d4)
        assert d_pan_opt is not None

        if float(rng.random()) < 0.65:
            # Whole-frame mini collage tile
            patch_img, patch_pan_opt = resize_img_and_pan(d_img, d_pan_opt, ph, pw)
            assert patch_pan_opt is not None
            patch_pan = patch_pan_opt
        else:
            # Resized crop from donor image
            dh, dw = d_img.shape[:2]
            scale = max(float(ph) / max(1, dh), float(pw) / max(1, dw)) * float(rng.uniform(1.0, 1.5))
            nh = max(ph, int(round(dh * scale)))
            nw = max(pw, int(round(dw * scale)))
            rs_i, rs_p = resize_img_and_pan(d_img, d_pan_opt, nh, nw)
            assert rs_p is not None
            sy = int(rng.integers(0, max(1, nh - ph + 1)))
            sx = int(rng.integers(0, max(1, nw - pw + 1)))
            patch_img = rs_i[sy : sy + ph, sx : sx + pw]
            patch_pan = rs_p[sy : sy + ph, sx : sx + pw]

        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        if per_patch_photo and float(rng.random()) < 0.70:
            patch_img = apply_photometric_degradations_v3(patch_img, rng, invert_prob=0.10, clean_prob=0.20)
        out_img[y0 : y0 + ph, x0 : x0 + pw] = patch_img

        out_patch_pan = np.zeros((ph, pw), dtype=np.int32)
        p_uniq, p_cnts = np.unique(patch_pan, return_counts=True)
        for sid, cnt in zip(p_uniq.tolist(), p_cnts.tolist()):
            if sid == 0 or cnt < 8:
                continue
            cid = p_cat.get(int(sid))
            if cid is None:
                continue
            pmask = patch_pan == sid
            if cid in cfg.STUFF_CLASSES:
                out_patch_pan[pmask] = 1
                seg_cat[1] = int(cid)
            else:
                out_patch_pan[pmask] = next_id
                seg_cat[next_id] = int(cid)
                orig_thing_areas[next_id] = int(cnt)
                next_id += 1
        work_pan[y0 : y0 + ph, x0 : x0 + pw] = out_patch_pan

    # Prune severely occluded slivers (<15% surviving area or <8 px for Things)
    final_pan = np.zeros((h, w), dtype=np.int32)
    final_cat: dict[int, int] = {}
    uniq_final, cnt_final = np.unique(work_pan, return_counts=True)
    for sid, cnt in zip(uniq_final.tolist(), cnt_final.tolist()):
        if sid == 0 or cnt <= 0:
            continue
        cid = seg_cat.get(int(sid))
        if cid is None:
            continue
        if cid in cfg.STUFF_CLASSES:
            final_pan[work_pan == sid] = sid
            final_cat[sid] = cid
        else:
            orig_a = orig_thing_areas.get(sid, cnt)
            if cnt >= 8 and (float(cnt) / float(max(1, orig_a))) >= 0.15:
                final_pan[work_pan == sid] = sid
                final_cat[sid] = cid

    return np.ascontiguousarray(out_img), np.ascontiguousarray(final_pan), final_cat


def apply_square_1024_transform(
    img_u8: np.ndarray,
    pan_map: np.ndarray | None,
    mode: str,
    rng: np.random.Generator,
    target_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert image + panoptic map into (target_size, target_size) via crop_resize or pad_resize."""
    h, w = img_u8.shape[:2]
    if mode == "crop_resize":
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        for _ in range(5):
            cy = int(rng.integers(0, max(1, h - side + 1)))
            cx = int(rng.integers(0, max(1, w - side + 1)))
            if pan_map is None or np.any(pan_map[cy : cy + side, cx : cx + side] > 0):
                y0, x0 = cy, cx
                break
        crop_img = img_u8[y0 : y0 + side, x0 : x0 + side]
        crop_pan = pan_map[y0 : y0 + side, x0 : x0 + side] if pan_map is not None else None
        return resize_img_and_pan(crop_img, crop_pan, target_size, target_size)

    # pad_resize (aspect-preserving letterbox)
    scale = float(target_size) / float(max(h, w))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    rs_img, rs_pan = resize_img_and_pan(img_u8, pan_map, nh, nw)
    canvas_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    oy = (target_size - nh) // 2
    ox = (target_size - nw) // 2
    canvas_img[oy : oy + nh, ox : ox + nw] = rs_img
    if rs_pan is None:
        return canvas_img, None
    canvas_pan = np.zeros((target_size, target_size), dtype=rs_pan.dtype)
    canvas_pan[oy : oy + nh, ox : ox + nw] = rs_pan
    return canvas_img, canvas_pan


def apply_val_corruption(
    img_u8: np.ndarray,
    pan_map: np.ndarray | None,
    recipe_json: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deterministically apply a V1 Val-Corrupted recipe to an RGB image and panoptic map."""
    recipe: dict[str, Any] = json.loads(recipe_json)
    rng = np.random.default_rng(int(seed))

    out_img, out_pan = img_u8.copy(), (pan_map.copy() if pan_map is not None else None)

    if recipe.get("geom_mode") == "sq1024":
        out_img, out_pan = apply_square_1024_transform(
            out_img, out_pan, recipe.get("sq_submode", "pad_resize"), rng, target_size=1024
        )
    d4_code = int(recipe.get("d4_code", 0))
    if d4_code != 0:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, d4_code)

    if recipe.get("primary") == "blur":
        if recipe.get("blur_type") == "gaussian":
            out_img = apply_gaussian_blur(out_img, float(recipe.get("blur_sigma", 3.0)))
        elif recipe.get("blur_type") == "motion":
            out_img = apply_motion_blur(
                out_img,
                int(recipe.get("motion_ksize", 15)),
                float(recipe.get("motion_angle", 0.0)),
            )

    cm = recipe.get("color_mode", "none")
    out_img = apply_photometric_shift(
        out_img,
        luma_scale=float(recipe.get("luma_scale", 1.0)),
        contrast_scale=float(recipe.get("contrast_scale", 1.0)),
        tint_rgb=recipe.get("tint_rgb", [0, 0, 0]) if cm == "tint" else [0, 0, 0],
        invert=(cm == "invert"),
        to_gray=(cm == "gray"),
    )

    if recipe.get("primary") == "rgb_noise":
        out_img = apply_rgb_gaussian_noise(out_img, float(recipe.get("noise_sigma", 35.0)), rng)

    return out_img, out_pan


def sample_val_v2_recipe(rng: np.random.Generator) -> dict[str, Any]:
    """Sample a V2 test-matched validation corruption recipe (with stacked blur+noise, mult filter, dark, warp, local)."""
    # Independent blur (32%)
    has_blur = float(rng.random()) < 0.32
    blur_type = "none"
    blur_sigma = 0.0
    motion_ksize = 0
    motion_angle = 0.0
    if has_blur:
        if float(rng.random()) < 0.50:
            blur_type = "gaussian"
            blur_sigma = float(rng.uniform(2.0, 6.5))
        else:
            blur_type = "motion"
            motion_ksize = int(rng.choice([11, 13, 15, 17, 19, 21, 23, 25, 27]))
            motion_angle = float(rng.uniform(0.0, 180.0))

    # Independent heavy RGB noise (63%) -> naturally stacks with blur (~20%)!
    has_noise = float(rng.random()) < 0.63
    noise_sigma = float(rng.uniform(30.0, 60.0)) if has_noise else 0.0

    # Extreme darkness (14%) vs mild darkening
    if float(rng.random()) < 0.14:
        luma_scale = float(rng.uniform(0.18, 0.48))
    else:
        luma_scale = float(rng.uniform(0.65, 1.00))
    contrast_scale = float(rng.uniform(0.82, 1.08))

    # Multiplicative color filter / inversion / gray
    p_col = float(rng.random())
    if p_col < 0.50:
        color_mode = "mult_filter"
        channel_gains = _sample_color_filter_gains(rng)
    elif p_col < 0.60:
        color_mode = "invert"
        channel_gains = [1.0, 1.0, 1.0]
    elif p_col < 0.64:
        color_mode = "gray"
        channel_gains = [1.0, 1.0, 1.0]
    else:
        color_mode = "none"
        channel_gains = [1.0, 1.0, 1.0]

    # Local circular blur spot (10%) or dark blob/vignette (10%)
    p_loc = float(rng.random())
    if p_loc < 0.10:
        local_effect = "blur_spot"
    elif p_loc < 0.20:
        local_effect = "dark_blob" if float(rng.random()) < 0.6 else "vignette"
    else:
        local_effect = "none"

    # Elastic sine wave (8%) or mild affine tilt (7%)
    p_warp = float(rng.random())
    if p_warp < 0.08:
        warp_mode = "wave"
    elif p_warp < 0.15:
        warp_mode = "affine"
    else:
        warp_mode = "none"

    # Geometry & CutMix: 20% sq1024 (pad_resize / crop_resize / cutmix_pair), plus 5% cutmix on orig
    p_geom = float(rng.random())
    if p_geom < 0.20:
        geom_mode = "sq1024"
        sq_submode = str(rng.choice(["pad_resize", "crop_resize", "cutmix_pair"]))
    elif p_geom < 0.25:
        geom_mode = "orig"
        sq_submode = "cutmix_orig"
    else:
        geom_mode = "orig"
        sq_submode = "none"

    d4_code = 0 if float(rng.random()) < 0.70 else int(rng.integers(1, 8))

    return {
        "blur_type": blur_type,
        "blur_sigma": round(blur_sigma, 4),
        "motion_ksize": motion_ksize,
        "motion_angle": round(motion_angle, 2),
        "noise_sigma": round(noise_sigma, 4),
        "luma_scale": round(luma_scale, 4),
        "contrast_scale": round(contrast_scale, 4),
        "color_mode": color_mode,
        "channel_gains": channel_gains,
        "local_effect": local_effect,
        "warp_mode": warp_mode,
        "geom_mode": geom_mode,
        "sq_submode": sq_submode,
        "d4_code": d4_code,
    }


def build_val_v2_recipes(
    val_image_ids: list[str],
    seed: int = cfg.SEED + 2026,
) -> dict[str, tuple[str, str | None]]:
    """Build deterministic V2 recipes and strictly in-fold CutMix partner IDs."""
    sorted_ids = sorted(set(str(x) for x in val_image_ids))
    rng = np.random.default_rng(int(seed))
    out: dict[str, tuple[str, str | None]] = {}
    n = len(sorted_ids)
    for idx, iid in enumerate(sorted_ids):
        rcp = sample_val_v2_recipe(rng)
        partner_id: str | None = None
        if rcp["sq_submode"] in ("cutmix_pair", "cutmix_orig") and n >= 2:
            off = int(rng.integers(1, n))
            partner_id = sorted_ids[(idx + off) % n]
        out[iid] = (json.dumps(rcp, sort_keys=True), partner_id)
    return out


def apply_val_corruption_v2(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    sid_cat: dict[int, int],
    recipe_json: str,
    seed: int,
    partner_sample: tuple[np.ndarray, np.ndarray, dict[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Deterministically apply a V2 Val-Corrupted recipe preserving panoptic labels and IDs."""
    recipe: dict[str, Any] = json.loads(recipe_json)
    rng = np.random.default_rng(int(seed))

    out_img = img_u8.copy()
    out_pan = pan_map.copy()
    out_cat = dict(sid_cat)

    # 1. Geometry / CutMix / sq1024
    gm = recipe.get("geom_mode", "orig")
    sqm = recipe.get("sq_submode", "none")
    if sqm == "cutmix_pair" and partner_sample is not None:
        sq_base_img, sq_base_pan = apply_square_1024_transform(out_img, out_pan, "pad_resize", rng, target_size=1024)
        assert sq_base_pan is not None
        out_img, out_pan, out_cat = apply_cutmix_panoptic(
            (sq_base_img, sq_base_pan, out_cat), [partner_sample], target_size=None, rng=rng
        )
    elif sqm == "cutmix_orig" and partner_sample is not None:
        out_img, out_pan, out_cat = apply_cutmix_panoptic(
            (out_img, out_pan, out_cat), [partner_sample], target_size=None, rng=rng
        )
    elif gm == "sq1024":
        subm = sqm if sqm in ("crop_resize", "pad_resize") else "pad_resize"
        out_img, pan_sq = apply_square_1024_transform(out_img, out_pan, subm, rng, target_size=1024)
        assert pan_sq is not None
        out_pan = pan_sq

    # 2. D4 orientation + elastic/affine warp
    d4_code = int(recipe.get("d4_code", 0))
    if d4_code != 0:
        out_img, pan_d4 = apply_d4_transform(out_img, out_pan, d4_code)
        assert pan_d4 is not None
        out_pan = pan_d4

    warp_mode = recipe.get("warp_mode", "none")
    if warp_mode in ("wave", "affine"):
        out_img, pan_w = apply_elastic_or_affine_warp(out_img, out_pan, rng, mode=warp_mode)
        assert pan_w is not None
        out_pan = pan_w

    # 3. Optical blur before sensor noise
    btype = recipe.get("blur_type", "none")
    if btype == "gaussian":
        out_img = apply_gaussian_blur(out_img, float(recipe.get("blur_sigma", 3.0)))
    elif btype == "motion":
        out_img = apply_motion_blur(
            out_img,
            int(recipe.get("motion_ksize", 15)),
            float(recipe.get("motion_angle", 0.0)),
        )

    # 4. Multiplicative color filter, darkness, contrast, invert, grayscale
    cm = recipe.get("color_mode", "none")
    gains = recipe.get("channel_gains", [1.0, 1.0, 1.0]) if cm == "mult_filter" else [1.0, 1.0, 1.0]
    out_img = apply_multiplicative_color_filter(
        out_img,
        channel_gains=gains,
        luma_scale=float(recipe.get("luma_scale", 1.0)),
        contrast_scale=float(recipe.get("contrast_scale", 1.0)),
        invert=(cm == "invert"),
        to_gray=(cm == "gray"),
    )

    # 5. Local blur spot / dark smudge blob / vignette
    loc = recipe.get("local_effect", "none")
    if loc in ("blur_spot", "dark_blob", "vignette"):
        out_img = apply_local_blur_or_blob(out_img, rng, mode=loc)

    # 6. High-frequency independent RGB Gaussian noise last
    nsig = float(recipe.get("noise_sigma", 0.0))
    if nsig > 0.0:
        out_img = apply_rgb_gaussian_noise(out_img, nsig, rng)

    # Keep only IDs still present after crop/warp
    present = set(np.unique(out_pan).tolist()) - {0}
    out_cat = {sid: cid for sid, cid in out_cat.items() if sid in present}
    return out_img, out_pan, out_cat


def sample_val_v3_recipe(rng: np.random.Generator) -> dict[str, Any]:
    """Sample a V3 test-matched validation corruption recipe (adds 16% real in-fold 2x2 collages!)."""
    rcp = sample_val_v2_recipe(rng)
    p_geom = float(rng.random())
    if p_geom < 0.16:
        rcp["geom_mode"] = "mosaic2x2"
        rcp["sq_submode"] = "mosaic2x2"
        # Real 2x2 collages in test sometimes also receive post-stitch blur or noise
        rcp["mosaic_post_blur"] = float(rng.uniform(1.5, 3.5)) if float(rng.random()) < 0.25 else 0.0
        rcp["mosaic_post_noise"] = float(rng.uniform(18.0, 48.0)) if float(rng.random()) < 0.50 else 0.0
    elif p_geom < 0.24:
        rcp["geom_mode"] = "sq1024"
        rcp["sq_submode"] = str(rng.choice(["pad_resize", "crop_resize", "cutmix_pair"]))
    elif p_geom < 0.30:
        rcp["geom_mode"] = "orig"
        rcp["sq_submode"] = "cutmix_orig"
    else:
        rcp["geom_mode"] = "orig"
        rcp["sq_submode"] = "none"
    return rcp


def build_val_v3_recipes(
    val_image_ids: list[str],
    seed: int = cfg.SEED + 4046,
) -> dict[str, tuple[str, list[str]]]:
    """Build deterministic V3 recipes with strictly in-fold CutMix (1) or Mosaic-2x2 (3) partner IDs."""
    sorted_ids = sorted(set(str(x) for x in val_image_ids))
    rng = np.random.default_rng(int(seed))
    out: dict[str, tuple[str, list[str]]] = {}
    n = len(sorted_ids)
    for idx, iid in enumerate(sorted_ids):
        rcp = sample_val_v3_recipe(rng)
        partners: list[str] = []
        if rcp["geom_mode"] == "mosaic2x2" and n >= 4:
            pool = [j for j in range(n) if j != idx]
            chosen = rng.choice(pool, size=3, replace=False).tolist()
            partners = [sorted_ids[int(j)] for j in chosen]
        elif rcp["sq_submode"] in ("cutmix_pair", "cutmix_orig") and n >= 2:
            off = int(rng.integers(1, n))
            partners = [sorted_ids[(idx + off) % n]]
        out[iid] = (json.dumps(rcp, sort_keys=True), partners)
    return out


def apply_val_corruption_v3(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    sid_cat: dict[int, int],
    recipe_json: str,
    seed: int,
    partner_samples: list[tuple[np.ndarray, np.ndarray, dict[int, int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Deterministically apply a V3 Val-Corrupted recipe (including 1024x1024 2x2 mosaics)."""
    recipe: dict[str, Any] = json.loads(recipe_json)
    if recipe.get("geom_mode") == "mosaic2x2" and partner_samples and len(partner_samples) >= 3:
        rng = np.random.default_rng(int(seed))
        m_img, m_pan, m_cat = apply_mosaic_2x2_v3(
            [(img_u8, pan_map, sid_cat)] + list(partner_samples[:3]),
            train_size=1024,
            rng=rng,
            invert_prob=0.06,
        )
        pb = float(recipe.get("mosaic_post_blur", 0.0))
        if pb > 0.0:
            m_img = apply_gaussian_blur(m_img, pb)
        pn = float(recipe.get("mosaic_post_noise", 0.0))
        if pn > 0.0:
            m_img = apply_rgb_gaussian_noise(m_img, pn, rng)
        present = set(np.unique(m_pan).tolist()) - {0}
        m_cat = {sid: cid for sid, cid in m_cat.items() if sid in present}
        return m_img, m_pan, m_cat
    partner_one = partner_samples[0] if partner_samples else None
    return apply_val_corruption_v2(img_u8, pan_map, sid_cat, recipe_json, seed=seed, partner_sample=partner_one)


def _random_scale_and_crop(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    target_size: int,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.5, 1.5),
    cover_crop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale preserving aspect ratio and take a foreground-aware crop to (target_size, target_size)."""
    h, w = img_u8.shape[:2]
    if cover_crop and float(rng.random()) < 0.85:
        # Cover crop fills >=100% of target_size without creating massive pure-black borders
        base_scale = float(target_size) / float(max(1, min(h, w)))
        scale = base_scale * float(rng.uniform(1.0, max(1.05, float(scale_range[1]))))
    else:
        base_scale = float(target_size) / float(max(1, max(h, w)))
        low_s = max(0.82, float(scale_range[0])) if cover_crop else float(scale_range[0])
        scale = base_scale * float(rng.uniform(low_s, float(scale_range[1])))
    nh = max(32, int(round(h * scale)))
    nw = max(32, int(round(w * scale)))
    rs_img, rs_pan = resize_img_and_pan(img_u8, pan_map, nh, nw)
    assert rs_pan is not None

    out_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    out_pan = np.zeros((target_size, target_size), dtype=rs_pan.dtype)

    if nh >= target_size and nw >= target_size:
        best_y, best_x = (nh - target_size) // 2, (nw - target_size) // 2
        for _ in range(5):
            cy = int(rng.integers(0, nh - target_size + 1))
            cx = int(rng.integers(0, nw - target_size + 1))
            if np.any(rs_pan[cy : cy + target_size, cx : cx + target_size] > 0):
                best_y, best_x = cy, cx
                break
        return (
            rs_img[best_y : best_y + target_size, best_x : best_x + target_size].copy(),
            rs_pan[best_y : best_y + target_size, best_x : best_x + target_size].copy(),
        )

    src_y0 = 0 if nh <= target_size else int(rng.integers(0, nh - target_size + 1))
    src_x0 = 0 if nw <= target_size else int(rng.integers(0, nw - target_size + 1))
    copy_h = min(nh, target_size)
    copy_w = min(nw, target_size)
    dst_y0 = 0 if nh >= target_size else int(rng.integers(0, target_size - nh + 1))
    dst_x0 = 0 if nw >= target_size else int(rng.integers(0, target_size - nw + 1))

    out_img[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = rs_img[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    out_pan[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = rs_pan[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    return out_img, out_pan


def apply_photometric_degradations(
    img_u8: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """V1 photometric degradations (kept intact for backward compatibility)."""
    h, w = img_u8.shape[:2]
    out_img = img_u8

    if float(rng.random()) < 0.25:
        if float(rng.random()) < 0.50:
            out_img = apply_gaussian_blur(out_img, float(rng.uniform(1.0, 5.0)))
        else:
            ks = int(rng.choice([7, 9, 11, 13, 15, 17, 19, 21, 23]))
            ang = float(rng.uniform(0.0, 180.0))
            out_img = apply_motion_blur(out_img, ks, ang)

    do_tint = float(rng.random()) < 0.50
    tint = [int(x) for x in rng.integers(-35, 36, size=3)] if do_tint else [0, 0, 0]
    luma_sc = float(rng.uniform(0.45, 1.10)) if do_tint else float(rng.uniform(0.80, 1.10))
    cont_sc = float(rng.uniform(0.65, 1.25)) if do_tint else float(rng.uniform(0.90, 1.10))
    invert = float(rng.random()) < 0.12
    to_gray = float(rng.random()) < 0.05
    if do_tint or invert or to_gray:
        out_img = apply_photometric_shift(
            out_img,
            luma_scale=luma_sc,
            contrast_scale=cont_sc,
            tint_rgb=tint,
            invert=invert,
            to_gray=to_gray,
        )

    if float(rng.random()) < 0.55:
        out_img = apply_rgb_gaussian_noise(out_img, float(rng.uniform(10.0, 60.0)), rng)

    if float(rng.random()) < 0.08:
        area_frac = float(rng.uniform(0.01, 0.05))
        box_area = area_frac * float(h * w)
        ar = float(rng.uniform(0.5, 2.0))
        bh = max(8, min(h // 3, int(round(np.sqrt(box_area / ar)))))
        bw = max(8, min(w // 3, int(round(np.sqrt(box_area * ar)))))
        by = int(rng.integers(0, max(1, h - bh + 1)))
        bx = int(rng.integers(0, max(1, w - bw + 1)))
        fill_val = int(rng.integers(0, 81))
        out_img = out_img.copy()
        out_img[by : by + bh, bx : bx + bw, :] = fill_val

    return out_img


def apply_photometric_degradations_v2(
    img_u8: np.ndarray,
    rng: np.random.Generator,
    invert_prob: float = 0.05,
) -> np.ndarray:
    """V2 test-matched degradations: stacked blur + multiplicative filters + extreme dark + local blur/blob + RGB noise."""
    h, w = img_u8.shape[:2]
    out_img = img_u8

    # 1. Optical blur (p=0.35, stacks naturally with noise)
    if float(rng.random()) < 0.35:
        if float(rng.random()) < 0.50:
            out_img = apply_gaussian_blur(out_img, float(rng.uniform(1.5, 6.5)))
        else:
            ks = int(rng.choice([9, 11, 13, 15, 17, 19, 21, 23, 25, 27]))
            ang = float(rng.uniform(0.0, 180.0))
            out_img = apply_motion_blur(out_img, ks, ang)

    # 2. Multiplicative color filter / dark / invert / gray
    use_filter = float(rng.random()) < 0.55
    gains = _sample_color_filter_gains(rng) if use_filter else [1.0, 1.0, 1.0]
    if float(rng.random()) < 0.16:
        luma_sc = float(rng.uniform(0.18, 0.50))
    else:
        luma_sc = float(rng.uniform(0.65, 1.08))
    cont_sc = float(rng.uniform(0.80, 1.12))
    invert = float(rng.random()) < float(invert_prob)
    to_gray = float(rng.random()) < 0.05
    if use_filter or luma_sc < 0.99 or invert or to_gray:
        out_img = apply_multiplicative_color_filter(
            out_img,
            channel_gains=gains,
            luma_scale=luma_sc,
            contrast_scale=cont_sc,
            invert=invert,
            to_gray=to_gray,
        )

    # 3. Localized blur spot / dark smudge blob / vignette (p=0.25)
    if float(rng.random()) < 0.25:
        out_img = apply_local_blur_or_blob(out_img, rng, mode="auto")

    # 4. Heavy independent RGB noise (p=0.50; calibrated to <=1024px test noise regime)
    if float(rng.random()) < 0.50:
        nsig = float(rng.uniform(25.0, 62.0)) if float(rng.random()) < 0.75 else float(rng.uniform(8.0, 24.0))
        out_img = apply_rgb_gaussian_noise(out_img, nsig, rng)

    # 5. Small black occlusion box <= 4% area (p=0.06)
    if float(rng.random()) < 0.06:
        area_frac = float(rng.uniform(0.01, 0.04))
        box_area = area_frac * float(h * w)
        ar = float(rng.uniform(0.5, 2.0))
        bh = max(8, min(h // 3, int(round(np.sqrt(box_area / ar)))))
        bw = max(8, min(w // 3, int(round(np.sqrt(box_area * ar)))))
        by = int(rng.integers(0, max(1, h - bh + 1)))
        bx = int(rng.integers(0, max(1, w - bw + 1)))
        fill_val = int(rng.integers(0, 65))
        out_img = out_img.copy()
        out_img[by : by + bh, bx : bx + bw, :] = fill_val

    return out_img


def apply_train_augmentation(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    train_size: int,
    rng: np.random.Generator,
    aug_strength: str = "strong",
) -> tuple[np.ndarray, np.ndarray]:
    """V1 geometric + photometric augmentations."""
    if aug_strength == "light":
        out_img, out_pan = _random_scale_and_crop(img_u8, pan_map, train_size, rng, scale_range=(0.8, 1.25))
        if float(rng.random()) < 0.5:
            out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
        assert out_pan is not None
        return out_img, out_pan

    out_img, out_pan = _random_scale_and_crop(img_u8, pan_map, train_size, rng, scale_range=(0.5, 1.5))

    if float(rng.random()) < 0.50:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
    if float(rng.random()) < 0.20:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, 6)
    if float(rng.random()) < 0.35:
        k = int(rng.choice([1, 2, 3]))
        out_img, out_pan = apply_d4_transform(out_img, out_pan, k)

    out_img = apply_photometric_degradations(out_img, rng)
    assert out_pan is not None
    return out_img, out_pan


def apply_train_augmentation_v2(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    train_size: int,
    rng: np.random.Generator,
    aug_strength: str = "strong",
    apply_photometric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """V2 training augmentations including D4, sine-wave/affine warp, and stacked test-matched degradations."""
    if aug_strength == "light":
        out_img, out_pan = _random_scale_and_crop(img_u8, pan_map, train_size, rng, scale_range=(0.8, 1.25))
        if float(rng.random()) < 0.5:
            out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
        assert out_pan is not None
        return out_img, out_pan

    out_img, out_pan = _random_scale_and_crop(img_u8, pan_map, train_size, rng, scale_range=(0.5, 1.5))

    if float(rng.random()) < 0.50:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
    if float(rng.random()) < 0.10:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, 6)
    if float(rng.random()) < 0.30:
        k = int(rng.choice([1, 2, 3]))
        out_img, out_pan = apply_d4_transform(out_img, out_pan, k)

    if float(rng.random()) < 0.18:
        out_img, out_pan = apply_elastic_or_affine_warp(out_img, out_pan, rng, mode="auto")
        assert out_pan is not None

    if apply_photometric:
        out_img = apply_photometric_degradations_v2(out_img, rng)

    assert out_pan is not None
    return out_img, out_pan


def apply_mosaic_2x2(
    samples_4: list[tuple[np.ndarray, np.ndarray, dict[int, int]]],
    train_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Combine 4 panoptic samples into a 2x2 grid collage, unifying Stuff (Cat 1) and offsetting Things."""
    assert len(samples_4) == 4
    h2 = train_size // 2
    w2 = train_size // 2
    quads = [
        (0, h2, 0, w2),
        (0, h2, w2, train_size),
        (h2, train_size, 0, w2),
        (h2, train_size, w2, train_size),
    ]

    mosaic_img = np.zeros((train_size, train_size, 3), dtype=np.uint8)
    mosaic_pan = np.zeros((train_size, train_size), dtype=np.int32)
    merged_cat: dict[int, int] = {}
    stuff_id: int | None = None
    next_id = 2

    for (img_i, pan_i, cat_i), (y0, y1, x0, x1) in zip(samples_4, quads):
        qh, qw = y1 - y0, x1 - x0
        tile_img, tile_pan = resize_img_and_pan(img_i, pan_i, qh, qw)
        assert tile_pan is not None
        if float(rng.random()) < 0.5:
            tile_img, tile_pan = apply_d4_transform(tile_img, tile_pan, 4)
            assert tile_pan is not None

        mosaic_img[y0:y1, x0:x1] = tile_img
        out_tile_pan = np.zeros((qh, qw), dtype=np.int32)
        uniq_sids = np.unique(tile_pan)
        for sid in uniq_sids.tolist():
            if sid == 0:
                continue
            cid = cat_i.get(int(sid))
            if cid is None:
                continue
            mask = tile_pan == sid
            if cid in cfg.STUFF_CLASSES:
                if stuff_id is None:
                    stuff_id = 1
                    merged_cat[stuff_id] = int(cid)
                out_tile_pan[mask] = stuff_id
            else:
                out_tile_pan[mask] = next_id
                merged_cat[next_id] = int(cid)
                next_id += 1
        mosaic_pan[y0:y1, x0:x1] = out_tile_pan

    return mosaic_img, mosaic_pan, merged_cat


def _gt_cat_centroids(
    pan_map: np.ndarray,
    sid_to_cat: dict[int, int],
) -> tuple[tuple[float, float, int] | None, tuple[float, float, int] | None]:
    """Return normalized (y_mean, x_mean, count) for Cat 2 (furniture) and Cat 4 (lights/monitors)."""
    h, w = pan_map.shape[:2]
    if h <= 0 or w <= 0 or not sid_to_cat:
        return None, None
    c2_sids = [int(s) for s, c in sid_to_cat.items() if int(c) == 2]
    c4_sids = [int(s) for s, c in sid_to_cat.items() if int(c) == 4]
    c2_info: tuple[float, float, int] | None = None
    c4_info: tuple[float, float, int] | None = None
    if c2_sids:
        ys2, xs2 = np.nonzero(np.isin(pan_map, c2_sids))
        if len(ys2) > 0:
            c2_info = (float(ys2.mean() / h), float(xs2.mean() / w), int(len(ys2)))
    if c4_sids:
        ys4, xs4 = np.nonzero(np.isin(pan_map, c4_sids))
        if len(ys4) > 0:
            c4_info = (float(ys4.mean() / h), float(xs4.mean() / w), int(len(ys4)))
    return c2_info, c4_info


def is_strictly_upright_gt(pan_map: np.ndarray, sid_to_cat: dict[int, int]) -> bool:
    """Return True iff GT unambiguously shows upright vertical polarity (Cat 2 well below Cat 4)."""
    c2, c4 = _gt_cat_centroids(pan_map, sid_to_cat)
    if c2 is None or c4 is None or c2[2] < 40 or c4[2] < 15:
        return False
    dy = c2[0] - c4[0]
    dx = c2[1] - c4[1]
    return bool(dy > 0.12 and dy > 1.2 * abs(dx))


def canonicalize_upright_from_gt(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    sid_to_cat: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Rotate strongly rotated (90/180/270) training samples back to canonical upright using GT cues."""
    c2, c4 = _gt_cat_centroids(pan_map, sid_to_cat)
    if c2 is None or c4 is None or c2[2] < 20 or c4[2] < 10:
        return img_u8, pan_map, 0
    dy = c2[0] - c4[0]
    dx = c2[1] - c4[1]
    k_fix = 0
    if dy < -0.22 and abs(dy) > 1.3 * abs(dx):
        k_fix = 2
    elif abs(dx) > max(0.22, 1.4 * abs(dy)):
        k_fix = 3 if dx > 0.0 else 1
    if k_fix == 0:
        return img_u8, pan_map, 0
    out_img, out_pan = apply_d4_transform(img_u8, pan_map, k_fix)
    assert out_pan is not None
    return out_img, out_pan, k_fix


def apply_photometric_degradations_v3(
    img_u8: np.ndarray,
    rng: np.random.Generator,
    invert_prob: float = 0.04,
    clean_prob: float = 0.25,
) -> np.ndarray:
    """V3 test-calibrated degradations: 25% crisp clean rooms + 75% realistic blur/tint/dark/noise/invert."""
    h, w = img_u8.shape[:2]
    if float(rng.random()) < float(clean_prob):
        luma_mild = float(rng.uniform(0.92, 1.08))
        cont_mild = float(rng.uniform(0.94, 1.06))
        if abs(luma_mild - 1.0) < 0.015 and abs(cont_mild - 1.0) < 0.015:
            return img_u8
        return apply_multiplicative_color_filter(
            img_u8, channel_gains=(1.0, 1.0, 1.0), luma_scale=luma_mild, contrast_scale=cont_mild
        )

    out_img = img_u8
    # 1. Optical blur (p=0.30, realistic Gaussian or motion range)
    if float(rng.random()) < 0.30:
        if float(rng.random()) < 0.50:
            out_img = apply_gaussian_blur(out_img, float(rng.uniform(1.0, 4.5)))
        else:
            ks = int(rng.choice([7, 9, 11, 13, 15, 17, 19, 21]))
            out_img = apply_motion_blur(out_img, ks, float(rng.uniform(0.0, 180.0)))

    # 2. Color cast / extreme dark / archival B&W / invert
    use_filter = float(rng.random()) < 0.50
    gains = _sample_color_filter_gains(rng) if use_filter else [1.0, 1.0, 1.0]
    luma_sc = float(rng.uniform(0.20, 0.52)) if float(rng.random()) < 0.14 else float(rng.uniform(0.68, 1.08))
    cont_sc = float(rng.uniform(0.84, 1.12))
    invert = float(rng.random()) < float(invert_prob)
    to_gray = float(rng.random()) < 0.08
    if use_filter or abs(luma_sc - 1.0) > 0.02 or invert or to_gray:
        out_img = apply_multiplicative_color_filter(
            out_img,
            channel_gains=gains,
            luma_scale=luma_sc,
            contrast_scale=cont_sc,
            invert=invert,
            to_gray=to_gray,
        )

    # 3. Localized blur spot / smudge / vignette (p=0.20)
    if float(rng.random()) < 0.20:
        out_img = apply_local_blur_or_blob(out_img, rng, mode="auto")

    # 4. Calibrated RGB Gaussian noise (p=0.45)
    if float(rng.random()) < 0.45:
        nsig = float(rng.uniform(22.0, 58.0)) if float(rng.random()) < 0.60 else float(rng.uniform(6.0, 22.0))
        out_img = apply_rgb_gaussian_noise(out_img, nsig, rng)

    # 5. Small occlusion box <= 3% area (p=0.04)
    if float(rng.random()) < 0.04:
        area_frac = float(rng.uniform(0.01, 0.03))
        box_area = area_frac * float(h * w)
        ar = float(rng.uniform(0.5, 2.0))
        bh = max(8, min(h // 3, int(round(np.sqrt(box_area / ar)))))
        bw = max(8, min(w // 3, int(round(np.sqrt(box_area * ar)))))
        by = int(rng.integers(0, max(1, h - bh + 1)))
        bx = int(rng.integers(0, max(1, w - bw + 1)))
        out_img = out_img.copy()
        out_img[by : by + bh, bx : bx + bw, :] = int(rng.integers(0, 65))

    return out_img


def apply_train_augmentation_v3(
    img_u8: np.ndarray,
    pan_map: np.ndarray,
    train_size: int,
    rng: np.random.Generator,
    aug_strength: str = "strong",
    rot_prob: float = 0.20,
    clean_prob: float = 0.25,
    invert_prob: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """V3 augmentation: zero black-border cover crop, balanced D4 + clean/corrupted split."""
    if aug_strength == "light":
        out_img, out_pan = _random_scale_and_crop(
            img_u8, pan_map, train_size, rng, scale_range=(0.85, 1.25), cover_crop=True
        )
        if float(rng.random()) < 0.50:
            out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
        assert out_pan is not None
        return out_img, out_pan

    out_img, out_pan = _random_scale_and_crop(
        img_u8, pan_map, train_size, rng, scale_range=(0.82, 1.45), cover_crop=True
    )
    if float(rng.random()) < 0.50:
        out_img, out_pan = apply_d4_transform(out_img, out_pan, 4)
    if float(rng.random()) < float(rot_prob):
        k = int(rng.choice([1, 2, 3]))
        out_img, out_pan = apply_d4_transform(out_img, out_pan, k)

    out_img = apply_photometric_degradations_v3(
        out_img, rng, invert_prob=invert_prob, clean_prob=clean_prob
    )
    assert out_pan is not None
    return out_img, out_pan


def apply_mosaic_2x2_v3(
    samples_4: list[tuple[np.ndarray, np.ndarray, dict[int, int]]],
    train_size: int,
    rng: np.random.Generator,
    invert_prob: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """V3 2x2 Mosaic: randomized split point (0.35..0.65) + per-quadrant D4 rotation & photometrics."""
    assert len(samples_4) == 4
    yc = int(round(float(rng.uniform(0.36, 0.64)) * train_size))
    xc = int(round(float(rng.uniform(0.36, 0.64)) * train_size))
    quads = [(0, yc, 0, xc), (0, yc, xc, train_size), (yc, train_size, 0, xc), (yc, train_size, xc, train_size)]

    mosaic_img = np.zeros((train_size, train_size, 3), dtype=np.uint8)
    mosaic_pan = np.zeros((train_size, train_size), dtype=np.int32)
    merged_cat: dict[int, int] = {}
    stuff_id: int | None = None
    next_id = 2

    for (img_i, pan_i, cat_i), (y0, y1, x0, x1) in zip(samples_4, quads):
        qh, qw = y1 - y0, x1 - x0
        q_max = max(qh, qw)
        tile_img, tile_pan = _random_scale_and_crop(img_i, pan_i, q_max, rng, scale_range=(0.90, 1.35), cover_crop=True)
        tile_img = tile_img[:qh, :qw].copy()
        tile_pan = tile_pan[:qh, :qw].copy()
        if float(rng.random()) < 0.50:
            tile_img, tile_pan = apply_d4_transform(tile_img, tile_pan, 4)
            assert tile_pan is not None
        if float(rng.random()) < 0.25:
            # Inside a square-like quadrant or generic tile, rot 90/180/270 if shape allows
            k = 2 if qh != qw else int(rng.choice([1, 2, 3]))
            tile_img, tile_pan = apply_d4_transform(tile_img, tile_pan, k)
            assert tile_pan is not None
        if float(rng.random()) < 0.70:
            tile_img = apply_photometric_degradations_v3(tile_img, rng, invert_prob=invert_prob, clean_prob=0.15)

        mosaic_img[y0:y1, x0:x1] = tile_img
        out_tile_pan = np.zeros((qh, qw), dtype=np.int32)
        for sid in np.unique(tile_pan).tolist():
            if sid == 0:
                continue
            cid = cat_i.get(int(sid))
            if cid is None:
                continue
            mask = tile_pan == sid
            if cid in cfg.STUFF_CLASSES:
                if stuff_id is None:
                    stuff_id = 1
                    merged_cat[stuff_id] = int(cid)
                out_tile_pan[mask] = stuff_id
            else:
                out_tile_pan[mask] = next_id
                merged_cat[next_id] = int(cid)
                next_id += 1
        mosaic_pan[y0:y1, x0:x1] = out_tile_pan

    return mosaic_img, mosaic_pan, merged_cat
