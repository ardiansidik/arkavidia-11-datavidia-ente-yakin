"""Unified Pure-Vision Panoptic Model Factory & Inference Primitives (Mask2Former & EoMT-DINOv2)."""

from __future__ import annotations

import gc
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import task_4.src.config as cfg
from task_4.src.corruptions import resize_img_and_pan
from task_4.src.dataset import normalize_image_tensor
from task_4.src.restore import restore_image_conditional

FORBIDDEN_PROMPT_TOKENS: tuple[str, ...] = (
    "clip",
    "sam",
    "grounding",
    "oneformer",
    "seem",
    "florence",
    "llava",
    "qwen",
    "gemma",
    "blip",
    "owl",
    "gpt",
    "gemini",
)


def assert_pure_vision_name(model_name: str, model_type: str = "") -> None:
    """Strictly reject any prompt-based, VLM, CLIP, SAM, or text-conditioned model identifier."""
    combined = f"{model_name} {model_type}".lower()
    for tok in FORBIDDEN_PROMPT_TOKENS:
        if re.search(rf"(^|[^a-z0-9]){re.escape(tok)}([^a-z0-9]|$)", combined) or tok in combined:
            raise ValueError(
                f"FORBIDDEN MODEL IDENTIFIER '{model_name}' matched disallowed token '{tok}'! "
                "Task 4 permits 100% pure-vision non-prompt models only."
            )


def _resolve_model_cls(arch_type: str) -> tuple[Any, Any]:
    """Lazily resolve Hugging Face Config and ForUniversalSegmentation classes."""
    from transformers import AutoConfig, Mask2FormerConfig, Mask2FormerForUniversalSegmentation

    if arch_type == "mask2former":
        return Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    if arch_type == "eomt":
        from transformers import EomtConfig, EomtForUniversalSegmentation

        return EomtConfig, EomtForUniversalSegmentation

    # Fallback through AutoConfig
    from transformers import AutoModelForUniversalSegmentation

    return AutoConfig, AutoModelForUniversalSegmentation


_SEMANTIC_CLASS_EXACT: dict[int, set[str]] = {
    0: {
        "wall", "floor", "flooring", "ceiling", "column", "pillar", "stage",
        "ceiling-merged", "floor-wood", "floor-other-merged",
        "wall-brick", "wall-stone", "wall-tile", "wall-wood", "wall-other-merged",
    },
    1: {
        "chair", "armchair", "swivel chair", "seat", "table", "coffee table", "desk",
        "bench", "couch", "sofa", "stool", "cabinet", "bookcase", "shelf",
        "counter", "countertop", "wardrobe", "chest of drawers", "ottoman",
        "desk-stuff", "table-merged", "cupboard", "dining table",
    },
    2: {
        "windowpane", "window", "window-blind", "window-other",
        "door", "door-stuff", "screen door", "blackboard", "whiteboard",
    },
    3: {
        "lamp", "light", "chandelier", "sconce",
        "tv", "television", "television receiver", "monitor",
        "crt screen", "screen", "computer", "laptop",
    },
}


def compute_semantic_class_init_mapping(id2label: dict[Any, str] | None) -> dict[int, list[int]]:
    """Map pretrained pure-vision source label IDs into Task-4 target indices [0..3] via primary synonyms."""
    mapping: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
    if not id2label:
        return mapping
    for raw_k, raw_name in id2label.items():
        try:
            src_id = int(raw_k)
        except (TypeError, ValueError):
            continue
        parts = [p.strip().lower().replace("_", " ") for p in str(raw_name).split(",") if p.strip()]
        if not parts:
            continue
        p0 = parts[0]
        matched_cls: int | None = None
        for cls_idx in (2, 3, 1, 0):
            if p0 in _SEMANTIC_CLASS_EXACT[cls_idx]:
                matched_cls = cls_idx
                break
        if matched_cls is None:
            for alias in parts[1:]:
                for cls_idx in (2, 3, 1, 0):
                    if alias in _SEMANTIC_CLASS_EXACT[cls_idx]:
                        matched_cls = cls_idx
                        break
                if matched_cls is not None:
                    break
        if matched_cls is not None:
            mapping[matched_cls].append(src_id)
    for cls_idx in mapping:
        mapping[cls_idx] = sorted(set(mapping[cls_idx]))
    return mapping


def build_pure_vision_panoptic_model(
    model_name: str,
    num_labels: int = 4,
    num_queries: int | None = None,
    seed: int = cfg.SEED,
    from_pretrained_weights: bool = True,
    semantic_init: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build pure-vision Mask2Former or EoMT panoptic segmentation model adapted to 4 anonymous classes."""
    import transformers
    from transformers import AutoConfig

    assert_pure_vision_name(model_name)
    src_cfg = AutoConfig.from_pretrained(model_name)
    arch_type = str(getattr(src_cfg, "model_type", "mask2former")).lower()
    assert_pure_vision_name(model_name, arch_type)

    _, model_cls = _resolve_model_cls(arch_type)
    dst_cfg = AutoConfig.from_pretrained(model_name)
    src_num_queries = int(getattr(src_cfg, "num_queries", 100))
    if num_queries is None or int(num_queries) <= 0:
        # Preserve native EoMT 200 queries or upgrade Mask2Former to 250 queries
        target_queries = src_num_queries if arch_type == "eomt" else 250
    else:
        target_queries = int(num_queries)

    dst_cfg.num_labels = int(num_labels)
    dst_cfg.num_queries = int(target_queries)
    dst_cfg.id2label = {i: cfg.CLASS_NAMES[i + 1] for i in range(num_labels)}
    dst_cfg.label2id = {cfg.CLASS_NAMES[i + 1]: i for i in range(num_labels)}

    dst_model = model_cls(dst_cfg)
    mod_desc = (
        f"Pure-vision {arch_type} initialized from {model_name}; "
        f"num_labels {src_cfg.num_labels}->{num_labels}, num_queries {src_num_queries}->{target_queries}"
    )

    if from_pretrained_weights:
        src_model = model_cls.from_pretrained(model_name)
        src_sd = src_model.state_dict()
        dst_sd = dst_model.state_dict()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        sem_map = compute_semantic_class_init_mapping(getattr(src_cfg, "id2label", None)) if semantic_init else {0: [], 1: [], 2: [], 3: []}

        new_sd: dict[str, torch.Tensor] = {}
        for k, dst_t in dst_sd.items():
            if k in src_sd and src_sd[k].shape == dst_t.shape:
                new_sd[k] = src_sd[k].clone()
            elif (
                k in src_sd
                and src_sd[k].ndim == 2
                and src_sd[k].shape[1] == dst_t.shape[1]
                and ("queries_embedder" in k or "queries_features" in k or k.endswith("query.weight"))
            ):
                src_q = src_sd[k].shape[0]
                dst_q = dst_t.shape[0]
                reps = math.ceil(dst_q / src_q)
                tiled = src_sd[k].repeat(reps, 1)[:dst_q].clone()
                if dst_q > src_q:
                    noise = torch.randn((dst_q - src_q, dst_t.shape[1]), generator=gen, dtype=tiled.dtype) * 1e-3
                    tiled[src_q:] = tiled[src_q:] + noise
                new_sd[k] = tiled
            elif k in src_sd and (k.endswith("class_predictor.weight") or k.endswith("class_predictor.bias")):
                copied = dst_t.clone()
                src_w = src_sd[k]
                src_n_valid = int(src_w.shape[0]) - 1
                copied[-1] = src_w[-1].clone()
                if semantic_init:
                    for cls_idx in range(min(num_labels, 4)):
                        valid_src = [sid for sid in sem_map.get(cls_idx, []) if 0 <= sid < src_n_valid]
                        if valid_src:
                            copied[cls_idx] = src_w[valid_src].mean(dim=0).clone()
                new_sd[k] = copied
            else:
                new_sd[k] = dst_t.clone()

        dst_model.load_state_dict(new_sd, strict=True)
        del src_model, src_sd, new_sd
        gc.collect()
        if semantic_init and any(sem_map.values()):
            cnts = {c + 1: len(v) for c, v in sem_map.items()}
            mod_desc += f"; semantic class_predictor init counts={cnts} + preserved no_object."
        else:
            mod_desc += "; preserved no_object row in class_predictor."

    img_sz = getattr(dst_cfg, "image_size", None)
    if isinstance(img_sz, (list, tuple)):
        img_sz = int(max(img_sz))
    elif img_sz is not None:
        img_sz = int(img_sz)
    fixed_image_size = img_sz if arch_type == "eomt" else None

    meta = {
        "arch_type": arch_type,
        "model_name": model_name,
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "num_labels": int(num_labels),
        "num_queries": int(target_queries),
        "fixed_image_size": fixed_image_size,
        "pure_vision_verified": True,
        "modifications": mod_desc,
    }
    return dst_model, meta


def load_panoptic_checkpoint(
    ckpt_path: Path | str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load Mask2Former or EoMT purely from local state_dict checkpoint, freeing RAM immediately."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg_dict = dict(ckpt["model_config"])
    pmeta = ckpt.get("pretrained_meta", {})
    arch_type = str(
        mcfg_dict.get("model_type", pmeta.get("arch_type", "mask2former"))
    ).lower()
    model_name = str(pmeta.get("model_name", "unknown"))
    assert_pure_vision_name(model_name, arch_type)

    cfg_cls, model_cls = _resolve_model_cls(arch_type)
    if hasattr(cfg_cls, "from_dict"):
        mcfg = cfg_cls.from_dict(mcfg_dict)
    else:
        mcfg = cfg_cls.for_model(arch_type, **mcfg_dict)
    model = model_cls(mcfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    meta = {
        k: v
        for k, v in ckpt.items()
        if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict")
    }
    meta["arch_type"] = arch_type
    img_sz = getattr(mcfg, "image_size", None)
    if isinstance(img_sz, (list, tuple)):
        img_sz = int(max(img_sz))
    elif img_sz is not None:
        img_sz = int(img_sz)
    meta["fixed_image_size"] = pmeta.get("fixed_image_size", img_sz if arch_type == "eomt" else None)

    del ckpt
    gc.collect()
    model.to(device)
    model.eval()
    return model, meta


def get_differential_param_groups(
    model: torch.nn.Module,
    lr: float,
    arch_type: str = "mask2former",
    backbone_lr_mult: float = 0.1,
) -> list[dict[str, Any]]:
    """Build differential LR param groups (0.1x backbone vs 1.0x segmentation/query heads)."""
    backbone_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []

    if arch_type == "eomt":
        num_layers = int(getattr(model.config, "num_hidden_layers", 24))
        num_blocks = int(getattr(model.config, "num_blocks", 4))
        head_start_layer = max(0, num_layers - num_blocks)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(tok in name for tok in ("class_predictor", "mask_head", "query", "upscale")):
                head_params.append(param)
            else:
                m = re.search(r"(?:layers|layer|blocks)\.(\d+)\.", name)
                if m is not None and int(m.group(1)) >= head_start_layer:
                    head_params.append(param)
                else:
                    backbone_params.append(param)
    else:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "pixel_level_module.encoder" in name or "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(lr) * float(backbone_lr_mult)})
    groups.append({"params": head_params if head_params else list(model.parameters()), "lr": float(lr)})
    return groups


def compute_pad_and_resize_shape(
    orig_h: int,
    orig_w: int,
    infer_size: int,
    arch_type: str = "mask2former",
    fixed_image_size: int | None = None,
) -> dict[str, int]:
    """Compute aspect-preserving resize (rh, rw), network padded tensor (pad_h, pad_w), and mask crop."""
    target_max = int(fixed_image_size) if (arch_type == "eomt" and fixed_image_size) else int(infer_size)
    scale = float(target_max) / float(max(orig_h, orig_w))
    rh = max(32, min(target_max, int(round(orig_h * scale))))
    rw = max(32, min(target_max, int(round(orig_w * scale))))
    if arch_type == "eomt" and fixed_image_size:
        pad_h = int(fixed_image_size)
        pad_w = int(fixed_image_size)
    else:
        pad_h = int(math.ceil(rh / 32.0) * 32)
        pad_w = int(math.ceil(rw / 32.0) * 32)
    return {
        "target_max": target_max,
        "rh": rh,
        "rw": rw,
        "pad_h": pad_h,
        "pad_w": pad_w,
        "target_h": max(1, pad_h // 2),
        "target_w": max(1, pad_w // 2),
        "crop_h": max(1, int(round(rh * 0.5))),
        "crop_w": max(1, int(round(rw * 0.5))),
    }


def resolve_amp_dtype(amp_arg: str, device: torch.device) -> torch.dtype | None:
    """Resolve AMP dtype honoring Turing T4 (sm_75 -> fp16) vs Ampere+ (bf16)."""
    if device.type != "cuda" or amp_arg == "none":
        return None
    if amp_arg == "bf16":
        return torch.bfloat16
    if amp_arg == "fp16":
        return torch.float16
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def predict_raw_queries_unified(
    model: torch.nn.Module,
    img_u8: np.ndarray,
    device: torch.device,
    infer_size: int = 1024,
    amp_dtype: torch.dtype | None = None,
    use_restore: bool = False,
    invert_flag: bool = False,
    arch_type: str = "mask2former",
    fixed_image_size: int | None = None,
    out_max_side: int | None = None,
    restore_mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run unified forward pass on aspect-preserved image, optional restoration, returning logits (Q,5) & mask probs."""
    orig_h, orig_w = img_u8.shape[:2]
    geom = compute_pad_and_resize_shape(
        orig_h, orig_w, infer_size=infer_size, arch_type=arch_type, fixed_image_size=fixed_image_size
    )
    rh, rw = geom["rh"], geom["rw"]
    rs_img, _ = resize_img_and_pan(img_u8, None, rh, rw)

    eff_mode = restore_mode if restore_mode is not None else ("full" if use_restore else "none")
    if eff_mode != "none" or invert_flag:
        do_denoise = eff_mode in ("full", "chroma_mild", "dual_tta")
        d_mode = "full" if eff_mode == "full" else "chroma_mild"
        do_wb_dark = eff_mode in ("wb_dark", "chroma_mild", "dual_tta", "full")
        rs_img, _ = restore_image_conditional(
            rs_img,
            enable_denoise=do_denoise,
            enable_wb=do_wb_dark,
            enable_dark=do_wb_dark,
            invert_flag=invert_flag,
            denoise_mode=d_mode,
        )

    pv = normalize_image_tensor(rs_img)
    padded = torch.zeros((1, 3, geom["pad_h"], geom["pad_w"]), dtype=torch.float32)
    padded[0, :, :rh, :rw] = pv
    padded = padded.to(device, non_blocking=True)

    with torch.inference_mode():
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(pixel_values=padded)
        else:
            out = model(pixel_values=padded)

        cls_logits = out.class_queries_logits[0].float().cpu().numpy()
        m_logits = out.masks_queries_logits.float()
        m_up = F.interpolate(
            m_logits, size=(geom["target_h"], geom["target_w"]), mode="bilinear", align_corners=False
        )
        unpad = m_up[:, :, : geom["crop_h"], : geom["crop_w"]]
        if out_max_side is not None and max(geom["crop_h"], geom["crop_w"]) > int(out_max_side):
            s = float(out_max_side) / float(max(geom["crop_h"], geom["crop_w"]))
            oh_m = max(16, int(round(geom["crop_h"] * s)))
            ow_m = max(16, int(round(geom["crop_w"] * s)))
            unpad = F.interpolate(unpad, size=(oh_m, ow_m), mode="bilinear", align_corners=False)
        m_probs = torch.sigmoid(unpad[0]).cpu().numpy()

    return cls_logits, m_probs
