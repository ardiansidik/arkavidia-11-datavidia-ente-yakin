"""Pure-vision image restoration, occlusion masking, and pair normalization for Task 2.

Upgrades Step 1 after full 3,180-pair audit and visual verification:
  1. Warped black polygon border mask using 5x5 morphological opening before edge flood-fill
     (prevents 1-3px dark horizontal scanlines from bleeding into dark lakes/ponds).
  2. Native 1024px selective impulse de-speckling prior to LANCZOS downsampling + secondary
     512px isolated-static cleanup (handles salt-and-pepper and dense TV-static corruptions).
  3. Symmetrical 2-axis (horizontal row + vertical column) valid-masked 1D median de-striping.
  4. Cotton-core puffy cloud + smooth overcast cloud-veil occlusion mask (protects sharp white
     buildings and textured gray volcanic ash slopes).
  5. Rank-based monochrome / single-tint detector (`orth_std`) for luminance symmetrization.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_opening,
    gaussian_filter,
    label,
    median_filter,
    sobel,
    uniform_filter,
)


def find_border_black_mask(rgb: np.ndarray, black_thr: float = 0.018, dilate_px: int = 5) -> np.ndarray:
    """Return boolean mask of border-connected warped black padding (True = invalid padding)."""
    mx = rgb.max(axis=2)
    m1 = uniform_filter(mx, size=5)
    loc_std = np.sqrt(np.maximum(uniform_filter(mx * mx, size=5) - m1 * m1, 0.0))
    cand = (mx <= black_thr) | ((mx <= 0.045) & (loc_std <= 0.006))
    # Opening severs thin dark scanlines/shadows touching outer frame so flood-fill stays on borders
    cand_clean = binary_opening(cand, structure=np.ones((5, 5), dtype=bool))
    if not cand_clean.any():
        return np.zeros(cand.shape, dtype=bool)
    lbl, n_comp = label(cand_clean)
    if n_comp == 0:
        return np.zeros(cand.shape, dtype=bool)

    edge_ids = (
        set(np.unique(lbl[0:3, :]).tolist())
        | set(np.unique(lbl[-3:, :]).tolist())
        | set(np.unique(lbl[:, 0:3]).tolist())
        | set(np.unique(lbl[:, -3:]).tolist())
    )
    edge_ids.discard(0)
    if not edge_ids:
        return np.zeros(cand.shape, dtype=bool)

    border_mask = np.isin(lbl, list(edge_ids))
    if dilate_px > 0:
        border_mask = binary_dilation(border_mask, iterations=dilate_px)
    return border_mask


def selective_despeckle(rgb: np.ndarray, valid: np.ndarray, thr: float = 0.11, size: int = 3) -> tuple[np.ndarray, float]:
    """Remove isolated salt-and-pepper spikes using selective median replacement."""
    out = rgb.copy()
    g = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    mg = median_filter(g, size=size)
    spike = valid & (np.abs(g - mg) > thr)
    for c in range(3):
        mc = median_filter(out[..., c], size=size)
        spike |= valid & (np.abs(out[..., c] - mc) > (thr + 0.04))
    speckle_rate = float(spike.sum() / max(int(valid.sum()), 1))
    if speckle_rate > 0.0002:
        for c in range(3):
            mc = median_filter(out[..., c], size=size)
            out[..., c] = np.where(spike, mc, out[..., c])
    return out, speckle_rate


def destripe_2axis(
    rgb: np.ndarray,
    valid: np.ndarray,
    kernel: int = 13,
    min_energy: float = 0.0020,
) -> tuple[np.ndarray, float, float]:
    """Remove periodic horizontal row and vertical column scanline bias on valid interior pixels."""
    H, W, _ = rgb.shape
    out = rgb.copy()
    energies: list[float] = []

    for axis_sum, length, other in [(1, H, W), (0, W, H)]:
        cnt = valid.sum(axis=axis_sum)
        good = cnt >= max(24, other // 6)
        if good.sum() < kernel:
            energies.append(0.0)
            continue
        idx = np.arange(length)
        ax_e = []
        for c in range(3):
            ch = out[..., c]
            sums = np.where(valid, ch, 0.0).sum(axis=axis_sum)
            prof = np.zeros(length, dtype=np.float32)
            prof[good] = sums[good] / cnt[good]
            interp = np.interp(idx, idx[good], prof[good]).astype(np.float32)
            base = median_filter(interp, size=kernel)
            bias = np.clip(np.where(good, prof - base, 0.0), -0.15, 0.15).astype(np.float32)
            en = float(np.abs(bias[good]).mean())
            ax_e.append(en)
            if en > min_energy:
                shift = bias[:, None] if axis_sum == 1 else bias[None, :]
                out[..., c] = np.where(valid, np.clip(ch - shift, 0.0, 1.0), ch)
        energies.append(float(np.mean(ax_e)))

    return out, energies[0], energies[1]


def detect_cloud_mask(rgb: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """Detect puffy bright clouds and bright overcast veils without flagging sharp roofs or ash slopes."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-6)

    grad_sm = uniform_filter(np.hypot(sobel(gray, axis=1) / 4.0, sobel(gray, axis=0) / 4.0), size=11)
    hf_detail = uniform_filter(np.abs(gray - gaussian_filter(gray, sigma=2.0)), size=15)

    bright_neu = valid & (gray > 0.83) & (sat < 0.17)
    core1 = binary_erosion(bright_neu, iterations=3) & (grad_sm < 0.042) & (hf_detail < 0.030)

    # Strictly >= 0.61 gray protects lower-brightness textured volcanic ash slopes (0.45-0.55)
    overcast = valid & (gray > 0.61) & (sat < 0.12) & (hf_detail < 0.011) & (grad_sm < 0.025)
    core2 = binary_erosion(overcast, iterations=4)

    seeds = np.zeros_like(valid)
    for core, min_sz in [(core1, 110), (core2, 700)]:
        lbl, n = label(core)
        if n > 0:
            cnts = np.bincount(lbl.ravel())
            keep = cnts >= min_sz
            keep[0] = False
            seeds |= keep[lbl]

    if not seeds.any():
        return np.zeros_like(valid), 0.0

    halo_cand = valid & (gray > 0.56) & (sat < 0.21) & (hf_detail < 0.024)
    grown = binary_dilation(seeds, iterations=5) & (halo_cand | bright_neu)
    for _ in range(5):
        grown = binary_dilation(grown, iterations=3) & halo_cand
    grown |= binary_dilation(seeds, iterations=4)
    cloud = binary_dilation(grown, iterations=3) & valid
    return cloud, float(cloud.sum() / max(int(valid.sum()), 1))


def detect_monochrome(rgb: np.ndarray, valid: np.ndarray, thr: float = 0.013) -> tuple[bool, float]:
    """Return True if valid RGB pixels lie near a 1D line (grayscale or single-tint monochrome)."""
    pts = rgb[valid]
    if len(pts) < 50:
        return False, 1.0
    if len(pts) > 8000:
        pts = pts[:: len(pts) // 8000]
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(len(pts) - 1, 1)
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    orth_std = float(np.sqrt(max(eig[1] + eig[2], 0.0)))
    return orth_std < thr, orth_std


def clean_image_v2(
    img_path: Path,
    out_size: int = 512,
    despeckle_native: bool = True,
) -> dict:
    """Full Step 1 restoration + border/cloud/monochrome audit for one image."""
    with Image.open(img_path) as im:
        rgb_pil = im.convert("RGB")
        if despeckle_native and rgb_pil.size[0] >= 512:
            arr_nat = np.asarray(rgb_pil, dtype=np.float32) / 255.0
            v_nat = arr_nat.max(axis=2) > 0.025
            arr_nat, spk_nat = selective_despeckle(arr_nat, v_nat, thr=0.11, size=3)
            u8_nat = np.clip(arr_nat * 255.0 + 0.5, 0, 255).astype(np.uint8)
            rgb_pil = Image.fromarray(u8_nat)
        else:
            spk_nat = 0.0

        if rgb_pil.size != (out_size, out_size):
            rgb_pil = rgb_pil.resize((out_size, out_size), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb_pil, dtype=np.float32) / 255.0

    bmask = find_border_black_mask(arr, black_thr=0.018, dilate_px=max(2, out_size // 100))
    valid = ~bmask
    if valid.sum() < 200:
        valid = np.ones((out_size, out_size), dtype=bool)
        bmask = ~valid

    # Secondary isolated static-blob cleanup strictly where 7x7 outlier spikes are very dense (>8.5%)
    g = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mg7 = median_filter(g, size=7)
    static_px = valid & (np.abs(g - mg7) > 0.15)
    static_rate = float(static_px.sum() / max(int(valid.sum()), 1))
    if static_rate > 0.085 and spk_nat > 0.002:
        for c in range(3):
            mc5 = median_filter(arr[..., c], size=5)
            arr[..., c] = np.where(static_px | (valid & (np.abs(arr[..., c] - mc5) > 0.13)), mc5, arr[..., c])

    arr, h_stripe, v_stripe = destripe_2axis(arr, valid, kernel=13, min_energy=0.0020)
    cloud, cloud_frac = detect_cloud_mask(arr, valid)
    clean_px = valid & (~cloud)
    is_mono, orth_sd = detect_monochrome(arr, clean_px if clean_px.sum() > 250 else valid)

    vmean = arr[valid].mean(axis=0)
    arr_filled = np.where(valid[..., None], arr, vmean[None, None, :]).astype(np.float32)
    return {
        "clean_rgb": arr_filled,
        "valid": valid,
        "cloud": cloud,
        "black_frac": float(bmask.mean()),
        "speckle_rate": float(spk_nat),
        "static_rate": float(static_rate),
        "h_stripe": float(h_stripe),
        "v_stripe": float(v_stripe),
        "cloud_frac": float(cloud_frac),
        "is_mono": bool(is_mono),
        "orth_sd": float(orth_sd),
    }


def dehaze_color_restore(rgb: np.ndarray, valid_mask: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Preserved backward-compatible gentle contrast restore (disabled by default)."""
    if strength <= 0.0 or valid_mask.sum() < 64:
        return rgb.astype(np.float32)
    out = rgb.copy()
    for c in range(3):
        v = out[..., c][valid_mask]
        q02, q98 = np.percentile(v, [2.0, 98.0])
        stretched = np.clip((out[..., c] - q02) / max(float(q98 - q02), 0.12), 0.0, 1.0)
        out[..., c] = strength * stretched + (1.0 - strength) * out[..., c]
    vm = out[valid_mask].mean(axis=0)
    return np.where(valid_mask[..., None], out, vm[None, None, :]).astype(np.float32)


def load_and_clean_image(
    img_path: Path,
    work_size: int = 512,
    out_size: int = 224,
    dehaze_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Clean image using v2 pipeline and return (clean_rgb, valid_out, nuisance_dict)."""
    res = clean_image_v2(img_path, out_size=work_size, despeckle_native=True)
    clean_rgb = res["clean_rgb"]
    valid_w = res["valid"]
    if out_size != work_size:
        clean_u8 = np.clip(clean_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        clean_rgb = np.asarray(Image.fromarray(clean_u8).resize((out_size, out_size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        valid_out = np.asarray(Image.fromarray(valid_w.astype(np.uint8) * 255).resize((out_size, out_size), Image.Resampling.BILINEAR), dtype=np.float32) >= 200.0
    else:
        valid_out = valid_w

    if dehaze_strength > 0.0:
        clean_rgb = dehaze_color_restore(clean_rgb, valid_out, strength=dehaze_strength)

    nuisance = {
        "black_frac": res["black_frac"],
        "speckle_rate": res["speckle_rate"],
        "stripe_score": max(res["h_stripe"], res["v_stripe"]),
        "h_stripe": res["h_stripe"],
        "v_stripe": res["v_stripe"],
        "cloud_frac": res["cloud_frac"],
        "is_mono": float(res["is_mono"]),
    }
    return clean_rgb, valid_out, nuisance
