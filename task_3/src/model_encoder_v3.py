"""100% Pure Bidirectional Encoder V3 (Packed Multi-Query, Query-Pooled H=8 Coupled Head, Deep Supervision)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from task_3.src.features_encoder_v3 import (
    CAT_FEAT_SIZES_V3,
    ENC_VOCAB_SIZE,
    LETTER_OFFSET,
    NUM_COUNTERS_V3,
    OUT_ID_TO_CHAR,
    OUT_VOCAB_SIZE,
    ROLE_QRY_AUX_SLOT,
    STOP_ID,
    TARGET_SLOTS,
)

ENC_V3_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "n_layers": 2,
        "d_model": 64,
        "n_heads": 4,
        "hyp_dim": 64,
        "hyp_heads": 4,
        "hyp_layers": 2,
        "max_seq_len": 2560,
        "dropout": 0.0,
        "rope_theta": 10000.0,
        "n_hypotheses": 8,
    },
    "small": {
        "n_layers": 8,
        "d_model": 384,
        "n_heads": 6,
        "hyp_dim": 192,
        "hyp_heads": 4,
        "hyp_layers": 2,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 8,
    },
    "deep_small": {
        "n_layers": 12,
        "d_model": 384,
        "n_heads": 6,
        "hyp_dim": 192,
        "hyp_heads": 4,
        "hyp_layers": 2,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 8,
    },
    "base": {
        "n_layers": 12,
        "d_model": 512,
        "n_heads": 8,
        "hyp_dim": 256,
        "hyp_heads": 4,
        "hyp_layers": 2,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 8,
    },
    "med": {
        "n_layers": 14,
        "d_model": 576,
        "n_heads": 9,
        "hyp_dim": 256,
        "hyp_heads": 4,
        "hyp_layers": 2,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 8,
    },
}


def make_encoder_v3_config(
    preset: str = "small",
    variant: str = "conformer",
    **overrides: Any,
) -> dict[str, Any]:
    """Build primitive-only configuration dictionary for PureCipherEncoderV3."""
    assert preset in ENC_V3_PRESETS, f"Unknown preset {preset!r}"
    assert variant in ("transformer", "conformer"), f"Unknown variant {variant!r}"
    cfg: dict[str, Any] = dict(ENC_V3_PRESETS[preset])
    cfg["arch"] = "pure_encoder_v3"
    cfg["variant"] = str(variant)
    cfg["preset"] = str(preset)
    cfg["vocab_size"] = int(ENC_VOCAB_SIZE)
    cfg["out_vocab_size"] = int(OUT_VOCAB_SIZE)
    cfg["target_slots"] = int(TARGET_SLOTS)
    cfg["cat_feat_sizes"] = [int(x) for x in CAT_FEAT_SIZES_V3]
    cfg["num_counters"] = int(NUM_COUNTERS_V3)
    cfg.setdefault("soft_aux_feedback", False)
    cfg.update(overrides)
    cfg["soft_aux_feedback"] = bool(cfg.get("soft_aux_feedback", False))
    if "ffn_dim" not in cfg or cfg["ffn_dim"] is None:
        d_model = int(cfg["d_model"])
        cfg["ffn_dim"] = int(((int(8 * d_model / 3) + 63) // 64) * 64)
    assert cfg["d_model"] % cfg["n_heads"] == 0, "d_model must be divisible by n_heads"
    assert (cfg["d_model"] // cfg["n_heads"]) % 2 == 0, "head_dim must be even for RoPE"
    assert cfg["hyp_dim"] % cfg["hyp_heads"] == 0, "hyp_dim must be divisible by hyp_heads"
    return cfg


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables [max_seq_len, head_dim]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to [B, H, T, D]."""
    cos_t = cos.to(dtype=q.dtype)
    sin_t = sin.to(dtype=q.dtype)
    return (q * cos_t) + (_rotate_half(q) * sin_t), (k * cos_t) + (_rotate_half(k) * sin_t)


class ModularCounterEncoderV3(nn.Module):
    """FAQ #18 V3 GPU Fourier encoder over 12 cumulative counts mod {2..8} including spaces."""

    def __init__(self, d_model: int, num_counters: int = NUM_COUNTERS_V3) -> None:
        super().__init__()
        self.num_counters = int(num_counters)
        self.in_dim = self.num_counters * 13 + 6
        self.proj = nn.Linear(self.in_dim, d_model, bias=False)
        self.register_buffer(
            "scale",
            torch.tensor([64.0, 32.0, 72.0, 64.0, 32.0, 72.0], dtype=torch.float32),
            persistent=False,
        )
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)

    def forward(self, counters: torch.Tensor) -> torch.Tensor:
        c = counters.float()  # [B, L, 12]
        feats: list[torch.Tensor] = [torch.cos(math.pi * c)]
        for p in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
            ang = (2.0 * math.pi / p) * c
            feats.append(torch.sin(ang))
            feats.append(torch.cos(ang))
        mag = c[..., (0, 1, 4, 6, 7, 10)] / self.scale
        feats.append(mag)
        raw = torch.cat(feats, dim=-1)
        return self.proj(raw.to(dtype=self.proj.weight.dtype))


class BidirectionalSelfAttention(nn.Module):
    """Strictly non-causal bidirectional RoPE self-attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q, k, v = self.qkv_proj(x).split(self.d_model, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)
        drop_p = self.dropout if self.training else 0.0

        mask = attn_bias
        if mask is not None and mask.dtype != q.dtype:
            mask = mask.to(dtype=q.dtype)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class MultiScaleConformerConvModule(nn.Module):
    """Multi-scale (k=3 + k=7) zero-pad-bleed depthwise separable 1D conv module."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.dw_conv7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model, bias=False)
        self.norm_mid = RMSNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, pad_mask_3d: torch.Tensor | None = None) -> torch.Tensor:
        u = self.norm(x)
        a, b = self.pw_in(u).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        if pad_mask_3d is not None:
            h = h * pad_mask_3d.to(dtype=h.dtype)
        h_t = h.transpose(1, 2)
        h = 0.5 * (self.dw_conv3(h_t) + self.dw_conv7(h_t)).transpose(1, 2)
        h = F.silu(self.norm_mid(h))
        out = self.drop(self.pw_out(h))
        if pad_mask_3d is not None:
            out = out * pad_mask_3d.to(dtype=out.dtype)
        return out


class EncoderV3Block(nn.Module):
    """Bidirectional Pre-Norm RoPE + optional Multi-Scale Conformer + SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        variant: str = "conformer",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_heads, dropout=dropout)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv_mod = MultiScaleConformerConvModule(d_model, dropout=dropout) if variant == "conformer" else None
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, ffn_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        pad_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.resid_drop(self.attn(self.norm1(x), cos=cos, sin=sin, attn_bias=attn_bias))
        if self.conv_mod is not None:
            x = x + self.conv_mod(x, pad_mask_3d=pad_mask_3d)
        x = x + self.mlp(self.norm2(x))
        return x


class HypSlotBlock(nn.Module):
    """Bidirectional non-causal slot-coordination block operating strictly over S=20 slots."""

    def __init__(self, hyp_dim: int, hyp_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hyp_dim = int(hyp_dim)
        self.hyp_heads = int(hyp_heads)
        self.head_dim = self.hyp_dim // self.hyp_heads
        self.dropout = float(dropout)

        self.norm1 = RMSNorm(self.hyp_dim)
        self.qkv = nn.Linear(self.hyp_dim, 3 * self.hyp_dim, bias=False)
        self.o_proj = nn.Linear(self.hyp_dim, self.hyp_dim, bias=False)
        self.drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm_c = RMSNorm(self.hyp_dim)
        self.dw_conv = nn.Conv1d(self.hyp_dim, self.hyp_dim, kernel_size=3, padding=1, groups=self.hyp_dim, bias=False)
        self.pw_c = nn.Linear(self.hyp_dim, self.hyp_dim, bias=False)
        self.drop_c = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(self.hyp_dim)
        self.mlp = SwiGLU(self.hyp_dim, 2 * self.hyp_dim, dropout=dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bsz_qh, n_slots, _ = z.shape
        u = self.norm1(z)
        q, k, v = self.qkv(u).split(self.hyp_dim, dim=-1)
        q = q.view(bsz_qh, n_slots, self.hyp_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz_qh, n_slots, self.hyp_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz_qh, n_slots, self.hyp_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(bsz_qh, n_slots, self.hyp_dim)
        z = z + self.drop1(self.o_proj(a))

        c = self.dw_conv(self.norm_c(z).transpose(1, 2)).transpose(1, 2)
        z = z + self.drop_c(self.pw_c(F.silu(c)))
        z = z + self.mlp(self.norm2(z))
        return z


class CoupledHypothesisHead(nn.Module):
    """Non-autoregressive H=8 bidirectional slot-refinement head."""

    def __init__(
        self,
        d_model: int,
        n_hypotheses: int,
        target_slots: int,
        out_vocab_size: int,
        hyp_dim: int = 192,
        hyp_heads: int = 4,
        hyp_layers: int = 2,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        self.n_hypotheses = int(n_hypotheses)
        self.target_slots = int(target_slots)
        self.out_vocab_size = int(out_vocab_size)
        self.hyp_dim = int(hyp_dim)

        self.slot_in = nn.Linear(d_model, self.hyp_dim, bias=False)
        self.ctx_in = nn.Linear(d_model, self.n_hypotheses * self.hyp_dim, bias=False)
        self.hyp_emb = nn.Parameter(torch.randn(1, 1, self.n_hypotheses, 1, self.hyp_dim) * 0.02)
        self.slot_pos_emb = nn.Parameter(torch.randn(1, 1, 1, self.target_slots, self.hyp_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [HypSlotBlock(self.hyp_dim, hyp_heads=hyp_heads, dropout=dropout) for _ in range(hyp_layers)]
        )
        self.final_norm = RMSNorm(self.hyp_dim)
        self.out_proj = nn.Linear(self.hyp_dim, self.out_vocab_size)

    def forward(self, h_tgt: torch.Tensor, q_ctx: torch.Tensor) -> torch.Tensor:
        # h_tgt: [B, Q, S, D], q_ctx: [B, Q, D]
        bsz, n_q, n_slots, _ = h_tgt.shape
        s_in = self.slot_in(h_tgt).unsqueeze(2)  # [B, Q, 1, S, hyp_dim]
        c_in = self.ctx_in(q_ctx).view(bsz, n_q, self.n_hypotheses, 1, self.hyp_dim)
        z = (s_in + c_in + self.hyp_emb + self.slot_pos_emb).reshape(
            bsz * n_q * self.n_hypotheses, n_slots, self.hyp_dim
        )
        for blk in self.blocks:
            z = blk(z)
        logits = self.out_proj(self.final_norm(z))
        return logits.view(bsz, n_q, self.n_hypotheses, n_slots, self.out_vocab_size).contiguous()


class PureCipherEncoderV3(nn.Module):
    """100% Pure Bidirectional Encoder V3: packed multi-query, pooled gate, H=8 coupled head, deep supervision."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg)
        self.variant = str(model_cfg.get("variant", "conformer"))
        self.vocab_size = int(model_cfg["vocab_size"])
        self.out_vocab_size = int(model_cfg.get("out_vocab_size", OUT_VOCAB_SIZE))
        self.target_slots = int(model_cfg.get("target_slots", TARGET_SLOTS))
        self.cat_feat_sizes = [int(x) for x in model_cfg.get("cat_feat_sizes", CAT_FEAT_SIZES_V3)]
        self.num_counters = int(model_cfg.get("num_counters", NUM_COUNTERS_V3))
        self.n_hypotheses = int(model_cfg.get("n_hypotheses", 8))

        self.n_layers = int(model_cfg["n_layers"])
        self.d_model = int(model_cfg["d_model"])
        self.n_heads = int(model_cfg["n_heads"])
        self.ffn_dim = int(model_cfg["ffn_dim"])
        self.hyp_dim = int(model_cfg.get("hyp_dim", 192))
        self.hyp_heads = int(model_cfg.get("hyp_heads", 4))
        self.hyp_layers = int(model_cfg.get("hyp_layers", 2))
        self.max_seq_len = int(model_cfg["max_seq_len"])
        self.dropout = float(model_cfg.get("dropout", 0.04))
        self.rope_theta = float(model_cfg.get("rope_theta", 10000.0))
        self.head_dim = self.d_model // self.n_heads
        self.soft_aux_feedback = bool(model_cfg.get("soft_aux_feedback", False))
        if self.soft_aux_feedback:
            if self.n_layers >= 6:
                s1 = (self.n_layers + 1) // 3 - 1
                s2 = (2 * self.n_layers + 1) // 3 - 1
                self.fb_layer_indices: list[int] = [s1, s2]  # 12L -> [3, 7]; 8L -> [2, 4]
            else:
                self.fb_layer_indices = [max(0, self.n_layers // 2 - 1)]
            self.mid_layer_idx = self.fb_layer_indices[-1]
        else:
            self.fb_layer_indices = []
            self.mid_layer_idx = max(0, self.n_layers // 2 - 1)

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.cat_embs = nn.ModuleList([nn.Embedding(sz, self.d_model) for sz in self.cat_feat_sizes])
        self.counter_enc = ModularCounterEncoderV3(self.d_model, num_counters=self.num_counters)
        self.emb_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

        self.blocks = nn.ModuleList(
            [
                EncoderV3Block(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    ffn_dim=self.ffn_dim,
                    variant=self.variant,
                    dropout=self.dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        if self.soft_aux_feedback:
            n_fb = len(self.fb_layer_indices)
            self.fb_norms = nn.ModuleList([RMSNorm(self.d_model) for _ in range(n_fb)])
            self.fb_aux_heads = nn.ModuleList([nn.Linear(self.d_model, self.out_vocab_size) for _ in range(n_fb)])
            self.fb_projs = nn.ModuleList([nn.Linear(self.out_vocab_size, self.d_model, bias=False) for _ in range(n_fb)])
            self.fb_out_norms = nn.ModuleList([RMSNorm(self.d_model) for _ in range(n_fb)])
            self.fb_gates = nn.ParameterList([nn.Parameter(torch.full((1,), 0.1)) for _ in range(n_fb)])

        self.final_norm = RMSNorm(self.d_model)

        self.q_ctx_proj = nn.Linear(4 * self.d_model, self.d_model, bias=False)
        self.q_ctx_norm = RMSNorm(self.d_model)
        self.gate_head = nn.Linear(self.d_model, self.n_hypotheses)
        self.len_head = nn.Linear(self.d_model, self.target_slots + 1)
        self.target_head = CoupledHypothesisHead(
            d_model=self.d_model,
            n_hypotheses=self.n_hypotheses,
            target_slots=self.target_slots,
            out_vocab_size=self.out_vocab_size,
            hyp_dim=self.hyp_dim,
            hyp_heads=self.hyp_heads,
            hyp_layers=self.hyp_layers,
            dropout=self.dropout,
        )
        self.aux_head = nn.Linear(self.d_model, self.out_vocab_size)

        # Deep supervision projections (evaluated only during training, zero inference cost)
        self.mid_norm = RMSNorm(self.d_model)
        self.mid_q_ctx_proj = nn.Linear(4 * self.d_model, self.d_model, bias=False)
        self.mid_q_ctx_norm = RMSNorm(self.d_model)
        self.mid_gate_head = nn.Linear(self.d_model, self.n_hypotheses)
        self.mid_target_head = nn.Linear(self.d_model, self.n_hypotheses * self.out_vocab_size)
        self.mid_aux_head: nn.Linear | None = None if self.soft_aux_feedback else nn.Linear(self.d_model, self.out_vocab_size)

        cos_buf, sin_buf = precompute_rope_cache(self.max_seq_len, self.head_dim, theta=self.rope_theta)
        self.register_buffer("rope_cos", cos_buf, persistent=False)
        self.register_buffer("rope_sin", sin_buf, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for emb in self.cat_embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)

        init_lins: list[nn.Linear] = [
            self.q_ctx_proj,
            self.gate_head,
            self.len_head,
            self.aux_head,
            self.mid_q_ctx_proj,
            self.mid_gate_head,
            self.mid_target_head,
            self.target_head.slot_in,
            self.target_head.ctx_in,
            self.target_head.out_proj,
        ]
        if self.mid_aux_head is not None:
            init_lins.append(self.mid_aux_head)
        if self.soft_aux_feedback:
            init_lins.extend(self.fb_aux_heads)
            init_lins.extend(self.fb_projs)
        for lin in init_lins:
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        hyp_resid = 0.02 / math.sqrt(max(1.0, 2.0 * len(self.target_head.blocks)))
        for hblk in self.target_head.blocks:
            nn.init.normal_(hblk.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(hblk.o_proj.weight, mean=0.0, std=hyp_resid)
            nn.init.normal_(hblk.dw_conv.weight, mean=0.0, std=0.02)
            nn.init.normal_(hblk.pw_c.weight, mean=0.0, std=hyp_resid)
            nn.init.normal_(hblk.mlp.w_gate_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(hblk.mlp.w_down.weight, mean=0.0, std=hyp_resid)

        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.mlp.w_gate_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=resid_std)
            if blk.conv_mod is not None:
                nn.init.normal_(blk.conv_mod.pw_in.weight, mean=0.0, std=0.02)
                nn.init.normal_(blk.conv_mod.dw_conv3.weight, mean=0.0, std=0.02)
                nn.init.normal_(blk.conv_mod.dw_conv7.weight, mean=0.0, std=0.02)
                nn.init.normal_(blk.conv_mod.pw_out.weight, mean=0.0, std=resid_std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _gather_query_features(
        self,
        h: torch.Tensor,
        q_tok_pos: torch.Tensor,
        target_slot_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, max_q, n_slots = target_slot_pos.shape
        cls_h = h[:, :1, :].expand(-1, max_q, -1)
        q_idx = q_tok_pos.unsqueeze(-1).expand(-1, -1, self.d_model)
        q_tok_h = h.gather(1, q_idx)

        flat_pos = target_slot_pos.view(bsz, max_q * n_slots)
        g_idx = flat_pos.unsqueeze(-1).expand(-1, -1, self.d_model)
        h_tgt = h.gather(1, g_idx).view(bsz, max_q, n_slots, self.d_model)

        q_pool = torch.cat(
            [cls_h, q_tok_h, h_tgt.mean(dim=2), h_tgt.max(dim=2).values],
            dim=-1,
        )
        return h_tgt, q_pool, q_tok_h

    def forward(
        self,
        input_ids: torch.Tensor,
        cat_feats: torch.Tensor,
        counters: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        q_tok_pos: torch.Tensor | None = None,
        target_slot_pos: torch.Tensor | None = None,
        return_mid: bool | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if not is_compiling:
            assert seq_len <= self.max_seq_len, f"Sequence len {seq_len} exceeds max_seq_len={self.max_seq_len}"

        use_mid = self.training if return_mid is None else bool(return_mid)

        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        cos = self.rope_cos[pos_ids].unsqueeze(1)
        sin = self.rope_sin[pos_ids].unsqueeze(1)

        x = self.tok_emb(input_ids)
        for f_idx, emb in enumerate(self.cat_embs):
            x = x + emb(cat_feats[:, :, f_idx])
        x = x + self.counter_enc(counters)
        x = self.emb_drop(x)

        attn_bias: torch.Tensor | None = None
        pad_mask_3d: torch.Tensor | None = None
        kpm_b: torch.Tensor | None = None
        if key_padding_mask is not None:
            kpm_b = key_padding_mask.bool()
            if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
                sdpa_dtype = torch.get_autocast_dtype("cuda")
            else:
                sdpa_dtype = x.dtype
            attn_bias = torch.zeros((bsz, 1, 1, seq_len), device=device, dtype=sdpa_dtype)
            attn_bias = attn_bias.masked_fill(~kpm_b.unsqueeze(1).unsqueeze(2), float("-inf"))
            if self.variant == "conformer":
                pad_mask_3d = kpm_b.unsqueeze(-1)

        aux_slot_mask_3d: torch.Tensor | None = None
        fb_stage_map: dict[int, int] = {}
        fb_aux_logits_list: list[torch.Tensor] = []
        if self.soft_aux_feedback:
            aux_slot_mask_2d = cat_feats[:, :, 0] == ROLE_QRY_AUX_SLOT
            if kpm_b is not None:
                aux_slot_mask_2d = aux_slot_mask_2d & kpm_b
            aux_slot_mask_3d = aux_slot_mask_2d.unsqueeze(-1).to(dtype=x.dtype)
            fb_stage_map = {l_idx: s_idx for s_idx, l_idx in enumerate(self.fb_layer_indices)}

        mid_hidden: torch.Tensor | None = None
        for l_idx, blk in enumerate(self.blocks):
            x = blk(x, cos=cos, sin=sin, attn_bias=attn_bias, pad_mask_3d=pad_mask_3d)
            if self.soft_aux_feedback and l_idx in fb_stage_map:
                s_idx = fb_stage_map[l_idx]
                fb_lg = self.fb_aux_heads[s_idx](self.fb_norms[s_idx](x))
                if use_mid:
                    fb_aux_logits_list.append(fb_lg)
                fb_probs = F.softmax(fb_lg.float(), dim=-1).to(dtype=x.dtype)
                letter_w = self.tok_emb.weight[LETTER_OFFSET : LETTER_OFFSET + 26].to(dtype=x.dtype)
                soft_tok = torch.matmul(fb_probs[..., :26], letter_w)
                soft_proj = self.fb_projs[s_idx](fb_probs)
                fb_delta = self.fb_out_norms[s_idx](soft_tok + soft_proj)
                assert aux_slot_mask_3d is not None
                x = x + (self.fb_gates[s_idx].to(dtype=x.dtype) * aux_slot_mask_3d) * fb_delta
            if use_mid and l_idx == self.mid_layer_idx:
                mid_hidden = x

        h = self.final_norm(x)
        aux_logits = self.aux_head(h)

        out: dict[str, Any] = {
            "aux_logits": aux_logits,
            "hidden": h,
        }
        if use_mid and self.soft_aux_feedback and fb_aux_logits_list:
            out["fb_aux_logits"] = fb_aux_logits_list

        if q_tok_pos is not None and target_slot_pos is not None:
            h_tgt, q_pool, _ = self._gather_query_features(h, q_tok_pos, target_slot_pos)
            q_ctx = F.silu(self.q_ctx_norm(self.q_ctx_proj(q_pool)))
            out["gate_logits"] = self.gate_head(q_ctx)
            out["len_logits"] = self.len_head(q_ctx)
            out["target_logits"] = self.target_head(h_tgt, q_ctx)

            if mid_hidden is not None:
                h_mid = self.mid_norm(mid_hidden)
                mid_tgt, mid_pool, _ = self._gather_query_features(h_mid, q_tok_pos, target_slot_pos)
                mid_ctx = F.silu(self.mid_q_ctx_norm(self.mid_q_ctx_proj(mid_pool)))
                if self.mid_aux_head is not None:
                    out["mid_aux_logits"] = self.mid_aux_head(h_mid)
                out["mid_gate_logits"] = self.mid_gate_head(mid_ctx)
                bsz_m, q_m, s_m, _ = mid_tgt.shape
                out["mid_target_logits"] = (
                    self.mid_target_head(mid_tgt)
                    .view(bsz_m, q_m, s_m, self.n_hypotheses, self.out_vocab_size)
                    .permute(0, 1, 3, 2, 4)
                    .contiguous()
                )
        elif mid_hidden is not None and self.mid_aux_head is not None:
            out["mid_aux_logits"] = self.mid_aux_head(self.mid_norm(mid_hidden))

        return out


def _compute_mix_nll_and_balance(
    gate_logits: torch.Tensor,
    tgt_logits: torch.Tensor,
    target_chars: torch.Tensor,
    target_active_mask: torch.Tensor,
    query_valid_mask: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = gate_logits.float()  # [B, Q, H]
    t = tgt_logits.float()   # [B, Q, H, S, V]
    _, _, n_hyp, _, _ = t.shape

    log_pi = F.log_softmax(g, dim=-1)  # [B, Q, H]
    log_probs = F.log_softmax(t, dim=-1)  # [B, Q, H, S, V]
    tgt_exp = target_chars.unsqueeze(2).expand(-1, -1, n_hyp, -1)  # [B, Q, H, S]
    true_logp = log_probs.gather(-1, tgt_exp.unsqueeze(-1)).squeeze(-1)  # [B, Q, H, S]

    ls = float(label_smoothing)
    if ls > 0.0:
        slot_logp = (1.0 - ls) * true_logp + ls * log_probs.mean(dim=-1)
    else:
        slot_logp = true_logp

    w_slot = target_active_mask.float()  # [B, Q, S]
    seq_logp_active = (slot_logp * w_slot.unsqueeze(2)).sum(dim=-1)  # [B, Q, H]
    w_sum = w_slot.sum(dim=-1).clamp_min(1.0)  # [B, Q]
    q_nll = -torch.logsumexp(log_pi + seq_logp_active, dim=-1) / w_sum  # [B, Q]

    q_valid = query_valid_mask.float()  # [B, Q]
    q_denom = q_valid.sum().clamp_min(1.0)
    mix_nll = (q_nll * q_valid).sum() / q_denom

    pi = F.softmax(g, dim=-1)
    mean_pi = (pi * q_valid.unsqueeze(-1)).sum(dim=(0, 1)) / q_denom
    balance_loss = float(n_hyp) * ((mean_pi - (1.0 / float(n_hyp))) ** 2).sum()
    return mix_nll, balance_loss


def _compute_masked_aux_ce(
    aux_logits: torch.Tensor,
    aux_targets_full: torch.Tensor,
    aux_mask_full: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    vocab_out = aux_logits.shape[-1]
    aw_flat = aux_mask_full.float().view(-1)
    aw_sum = aw_flat.sum()
    if bool((aw_sum > 0.0).item()):
        per_tok = F.cross_entropy(
            aux_logits.float().view(-1, vocab_out),
            aux_targets_full.view(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(label_smoothing),
        )
        return (per_tok * aw_flat).sum() / aw_sum.clamp_min(1.0)
    return aux_logits.sum() * 0.0


def compute_v3_encoder_loss(
    outputs: dict[str, Any],
    target_chars: torch.Tensor,
    target_len: torch.Tensor,
    target_active_mask: torch.Tensor,
    query_valid_mask: torch.Tensor,
    aux_targets_full: torch.Tensor,
    aux_mask_full: torch.Tensor,
    label_smoothing: float = 0.02,
    aux_weight: float = 0.80,
    balance_weight: float = 0.25,
    len_weight: float = 0.15,
    mid_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact stop-terminated packed multi-query H=8 Mixture NLL + deep supervision."""
    mix_nll, balance_loss = _compute_mix_nll_and_balance(
        outputs["gate_logits"],
        outputs["target_logits"],
        target_chars,
        target_active_mask,
        query_valid_mask,
        label_smoothing,
    )
    aux_loss = _compute_masked_aux_ce(outputs["aux_logits"], aux_targets_full, aux_mask_full, label_smoothing)

    n_slots = outputs["target_logits"].shape[3]
    len_loss = F.cross_entropy(
        outputs["len_logits"].float().view(-1, n_slots + 1),
        target_len.clamp(min=-100, max=n_slots).view(-1),
        ignore_index=-100,
        label_smoothing=float(label_smoothing),
    )

    total_loss = (
        mix_nll
        + float(aux_weight) * aux_loss
        + float(len_weight) * len_loss
        + float(balance_weight) * balance_loss
    )

    mid_mix_v = 0.0
    if "mid_target_logits" in outputs and mid_weight > 0.0:
        mid_mix, mid_bal = _compute_mix_nll_and_balance(
            outputs["mid_gate_logits"],
            outputs["mid_target_logits"],
            target_chars,
            target_active_mask,
            query_valid_mask,
            label_smoothing,
        )
        mid_aux = (
            _compute_masked_aux_ce(outputs["mid_aux_logits"], aux_targets_full, aux_mask_full, label_smoothing)
            if "mid_aux_logits" in outputs
            else mix_nll.new_zeros(())
        )
        total_loss = total_loss + float(mid_weight) * (mid_mix + 0.5 * mid_aux + 0.25 * float(balance_weight) * mid_bal)
        mid_mix_v = float(mid_mix.detach().item())

    fb_aux_v = 0.0
    if "fb_aux_logits" in outputs and mid_weight > 0.0 and len(outputs["fb_aux_logits"]) > 0:
        fb_list = outputs["fb_aux_logits"]
        fb_w = [0.4, 0.6] if len(fb_list) == 2 else [1.0 / float(len(fb_list))] * len(fb_list)
        fb_aux_loss = mix_nll.new_zeros(())
        for w_fb, fb_lg in zip(fb_w, fb_list):
            fb_aux_loss = fb_aux_loss + float(w_fb) * _compute_masked_aux_ce(
                fb_lg, aux_targets_full, aux_mask_full, label_smoothing
            )
        total_loss = total_loss + float(aux_weight) * 0.50 * fb_aux_loss
        fb_aux_v = float(fb_aux_loss.detach().item())

    stats = {
        "mix_nll": float(mix_nll.detach().item()),
        "aux_ce": float(aux_loss.detach().item()),
        "len_ce": float(len_loss.detach().item()),
        "gate_bal": float(balance_loss.detach().item()),
        "mid_nll": mid_mix_v,
        "fb_aux_ce": fb_aux_v,
    }
    return total_loss, stats


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def extract_v3_mixture_candidates(
    gate_logits_1d: torch.Tensor | np.ndarray,
    target_logits_3d: torch.Tensor | np.ndarray,
    len_logits_1d: torch.Tensor | np.ndarray | None = None,
    len_alpha: float = 0.0,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Extract coherent top-K words using exact stop-terminated log-prob (zero trailing slot sum)."""
    g_np = (
        gate_logits_1d.detach().float().cpu().numpy()
        if isinstance(gate_logits_1d, torch.Tensor)
        else np.asarray(gate_logits_1d, dtype=np.float32)
    )
    t_np = (
        target_logits_3d.detach().float().cpu().numpy()
        if isinstance(target_logits_3d, torch.Tensor)
        else np.asarray(target_logits_3d, dtype=np.float32)
    )

    n_hyp, n_slots, _ = t_np.shape
    t_mod = t_np.copy()
    t_mod[:, 0, STOP_ID] = -1e9  # Non-empty word invariant

    log_pi = _log_softmax_np(g_np, axis=-1)
    lp = _log_softmax_np(t_mod, axis=-1)
    lp_letters = lp[:, :, :26]
    lp_stop = lp[:, :, STOP_ID]

    # Exact stop-terminated term: for length L in 1..S-1, STOP occurs strictly at slot L; for L == S, 0.0
    stop_term = np.zeros((n_hyp, n_slots + 1), dtype=np.float64)
    stop_term[:, 1:n_slots] = lp_stop[:, 1:n_slots]

    len_lp: np.ndarray | None = None
    if len_logits_1d is not None and float(len_alpha) > 0.0:
        l_np = (
            len_logits_1d.detach().float().cpu().numpy()
            if isinstance(len_logits_1d, torch.Tensor)
            else np.asarray(len_logits_1d, dtype=np.float32)
        )
        len_lp = float(len_alpha) * _log_softmax_np(l_np, axis=-1)

    cand_seqs: set[tuple[int, ...]] = set()
    for h in range(n_hyp):
        best_c = np.argmax(lp_letters[h], axis=-1)
        best_lp = lp_letters[h, np.arange(n_slots), best_c]
        pref = np.cumsum(best_lp)
        len_scores = np.array(
            [
                pref[L - 1] + stop_term[h, L] + (float(len_lp[L]) if len_lp is not None else 0.0)
                for L in range(1, n_slots + 1)
            ],
            dtype=np.float64,
        )
        top_lengths = [int(i) + 1 for i in np.argsort(-len_scores)[:3]]

        for L in top_lengths:
            base = tuple(int(best_c[t]) for t in range(L))
            cand_seqs.add(base)

            deltas: list[tuple[float, int, int]] = []
            top4_idx = np.argsort(-lp_letters[h, :L, :], axis=-1)[:, :4]
            for t in range(L):
                cur_c = base[t]
                cur_lp = float(best_lp[t])
                for alt in top4_idx[t]:
                    alt_i = int(alt)
                    if alt_i != cur_c:
                        deltas.append((float(lp_letters[h, t, alt_i]) - cur_lp, t, alt_i))
            deltas.sort(key=lambda x: -x[0])

            for _, t, alt_i in deltas[:8]:
                s1 = list(base)
                s1[t] = alt_i
                cand_seqs.add(tuple(s1))

            top_local = deltas[:6]
            pair_cands: list[tuple[float, tuple[int, int, int, int]]] = []
            for i in range(len(top_local)):
                d1, t1, c1 = top_local[i]
                for j in range(i + 1, len(top_local)):
                    d2, t2, c2 = top_local[j]
                    if t1 != t2:
                        pair_cands.append((d1 + d2, (t1, c1, t2, c2)))
            pair_cands.sort(key=lambda x: -x[0])
            for _, (t1, c1, t2, c2) in pair_cands[:4]:
                s2 = list(base)
                s2[t1] = c1
                s2[t2] = c2
                cand_seqs.add(tuple(s2))

    scored: list[tuple[str, float]] = []
    for seq in cand_seqs:
        L = len(seq)
        arr_t = np.arange(L)
        arr_c = np.asarray(seq, dtype=np.int64)
        h_lps = log_pi + np.sum(lp_letters[:, arr_t, arr_c], axis=1) + stop_term[:, L]
        m = float(np.max(h_lps))
        mix_lp = m + math.log(float(np.sum(np.exp(h_lps - m))))
        if len_lp is not None:
            mix_lp += float(len_lp[L])
        word = "".join(OUT_ID_TO_CHAR[c] for c in seq)
        scored.append((word, mix_lp))

    if not scored:
        return [("ora", 1.0)]

    max_lp = max(lp_v for _, lp_v in scored)
    probs = [(w, math.exp(lp_v - max_lp)) for w, lp_v in scored]
    tot = sum(p for _, p in probs)
    normed = [(w, p / tot) for w, p in probs]
    normed.sort(key=lambda x: (-x[1], x[0]))
    return normed[:top_k]


def save_encoder_v3_checkpoint(
    path: Path | str,
    model: PureCipherEncoderV3,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save portable V3 checkpoint (primitive config + unwrapped CPU state_dict)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    if hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    payload: dict[str, Any] = {
        "model_cfg": dict(raw_model.cfg),
        "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
    }
    if extra is not None:
        for k, v in extra.items():
            payload[k] = v
    torch.save(payload, out_path)
    return out_path


def load_encoder_v3_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
    weights_only: bool = True,
) -> tuple[PureCipherEncoderV3, dict[str, Any]]:
    """Load portable V3 Pure Encoder checkpoint cleanly on CPU or GPU."""
    ckpt = torch.load(path, map_location=device, weights_only=weights_only)
    cfg = ckpt["model_cfg"]
    assert cfg.get("arch", "pure_encoder_v3") == "pure_encoder_v3", f"Unexpected checkpoint arch: {cfg.get('arch')}"
    model = PureCipherEncoderV3(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt
