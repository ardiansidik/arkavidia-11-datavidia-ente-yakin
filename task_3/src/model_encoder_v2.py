"""100% Pure Bidirectional Encoder V2 (Multi-Scale Conformer k=3/7, Fourier mod 2..8, Active-Weighted H=4)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from task_3.src.features_encoder_v2 import (
    CAT_FEAT_SIZES_V2,
    ENC_VOCAB_SIZE,
    NUM_COUNTERS_V2,
    OUT_ID_TO_CHAR,
    OUT_VOCAB_SIZE,
    STOP_ID,
    TARGET_SLOTS,
)

ENC_V2_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "n_layers": 2,
        "d_model": 64,
        "n_heads": 4,
        "max_seq_len": 2560,
        "dropout": 0.0,
        "rope_theta": 10000.0,
        "n_hypotheses": 4,
    },
    "small": {
        "n_layers": 8,
        "d_model": 384,
        "n_heads": 6,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 4,
    },
    "base": {
        "n_layers": 12,
        "d_model": 512,
        "n_heads": 8,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 4,
    },
    "med": {
        "n_layers": 14,
        "d_model": 576,
        "n_heads": 9,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 4,
    },
    "large": {
        "n_layers": 16,
        "d_model": 640,
        "n_heads": 10,
        "max_seq_len": 2560,
        "dropout": 0.04,
        "rope_theta": 10000.0,
        "n_hypotheses": 4,
    },
}


def make_encoder_v2_config(
    preset: str = "base",
    variant: str = "conformer",
    **overrides: Any,
) -> dict[str, Any]:
    """Build primitive-only configuration dictionary for PureCipherEncoderV2."""
    assert preset in ENC_V2_PRESETS, f"Unknown preset {preset!r}"
    assert variant in ("transformer", "conformer"), f"Unknown variant {variant!r}"
    cfg: dict[str, Any] = dict(ENC_V2_PRESETS[preset])
    cfg["arch"] = "pure_encoder_v2"
    cfg["variant"] = str(variant)
    cfg["preset"] = str(preset)
    cfg["vocab_size"] = int(ENC_VOCAB_SIZE)
    cfg["out_vocab_size"] = int(OUT_VOCAB_SIZE)
    cfg["target_slots"] = int(TARGET_SLOTS)
    cfg["cat_feat_sizes"] = [int(x) for x in CAT_FEAT_SIZES_V2]
    cfg["num_counters"] = int(NUM_COUNTERS_V2)
    cfg.update(overrides)
    if "ffn_dim" not in cfg or cfg["ffn_dim"] is None:
        d_model = int(cfg["d_model"])
        cfg["ffn_dim"] = int(((int(8 * d_model / 3) + 63) // 64) * 64)
    assert cfg["d_model"] % cfg["n_heads"] == 0, "d_model must be divisible by n_heads"
    assert (cfg["d_model"] // cfg["n_heads"]) % 2 == 0, "head_dim must be even for RoPE"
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


class ModularCounterEncoderV2(nn.Module):
    """FAQ #18 V2 GPU Fourier encoder over 12 cumulative counts mod {2..8} including spaces."""

    def __init__(self, d_model: int, num_counters: int = NUM_COUNTERS_V2) -> None:
        super().__init__()
        self.num_counters = int(num_counters)
        # 12 * (1 + 2 * 6) = 156 periodic + 6 normalized magnitudes = 162
        self.in_dim = self.num_counters * 13 + 6
        self.proj = nn.Linear(self.in_dim, d_model, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)

    def forward(self, counters: torch.Tensor) -> torch.Tensor:
        c = counters.float()  # [B, L, 12]
        feats: list[torch.Tensor] = [torch.cos(math.pi * c)]
        for p in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
            ang = (2.0 * math.pi / p) * c
            feats.append(torch.sin(ang))
            feats.append(torch.cos(ang))
        scale = torch.tensor([64.0, 32.0, 72.0, 64.0, 32.0, 72.0], device=c.device, dtype=torch.float32)
        mag = c[..., (0, 1, 4, 6, 7, 10)] / scale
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


class EncoderV2Block(nn.Module):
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


class PureCipherEncoderV2(nn.Module):
    """100% Pure Bidirectional Encoder V2 with 18 structural features, 12 counters, & H=4 heads."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg)
        self.variant = str(model_cfg.get("variant", "conformer"))
        self.vocab_size = int(model_cfg["vocab_size"])
        self.out_vocab_size = int(model_cfg.get("out_vocab_size", OUT_VOCAB_SIZE))
        self.target_slots = int(model_cfg.get("target_slots", TARGET_SLOTS))
        self.cat_feat_sizes = [int(x) for x in model_cfg.get("cat_feat_sizes", CAT_FEAT_SIZES_V2)]
        self.num_counters = int(model_cfg.get("num_counters", NUM_COUNTERS_V2))
        self.n_hypotheses = int(model_cfg.get("n_hypotheses", 4))

        self.n_layers = int(model_cfg["n_layers"])
        self.d_model = int(model_cfg["d_model"])
        self.n_heads = int(model_cfg["n_heads"])
        self.ffn_dim = int(model_cfg["ffn_dim"])
        self.max_seq_len = int(model_cfg["max_seq_len"])
        self.dropout = float(model_cfg.get("dropout", 0.04))
        self.rope_theta = float(model_cfg.get("rope_theta", 10000.0))
        self.head_dim = self.d_model // self.n_heads

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.cat_embs = nn.ModuleList([nn.Embedding(sz, self.d_model) for sz in self.cat_feat_sizes])
        self.counter_enc = ModularCounterEncoderV2(self.d_model, num_counters=self.num_counters)
        self.emb_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

        self.blocks = nn.ModuleList(
            [
                EncoderV2Block(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    ffn_dim=self.ffn_dim,
                    variant=self.variant,
                    dropout=self.dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.final_norm = RMSNorm(self.d_model)

        self.gate_head = nn.Linear(self.d_model, self.n_hypotheses)
        self.target_head = nn.Sequential(
            RMSNorm(self.d_model),
            nn.Linear(self.d_model, self.n_hypotheses * self.out_vocab_size),
        )
        self.aux_head = nn.Linear(self.d_model, self.out_vocab_size)
        self.len_head = nn.Linear(self.d_model, self.target_slots + 1)

        cos_buf, sin_buf = precompute_rope_cache(self.max_seq_len, self.head_dim, theta=self.rope_theta)
        self.register_buffer("rope_cos", cos_buf, persistent=False)
        self.register_buffer("rope_sin", sin_buf, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for emb in self.cat_embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.gate_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_head.bias)
        nn.init.normal_(self.target_head[1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.target_head[1].bias)
        nn.init.normal_(self.aux_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.aux_head.bias)
        nn.init.normal_(self.len_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.len_head.bias)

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

    def forward(
        self,
        input_ids: torch.Tensor,
        cat_feats: torch.Tensor,
        counters: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        target_slot_pos: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if not is_compiling:
            assert seq_len <= self.max_seq_len, f"Sequence len {seq_len} exceeds max_seq_len={self.max_seq_len}"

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

        for blk in self.blocks:
            x = blk(x, cos=cos, sin=sin, attn_bias=attn_bias, pad_mask_3d=pad_mask_3d)

        h = self.final_norm(x)
        cls_h = h[:, 0, :]
        gate_logits = self.gate_head(cls_h)
        len_logits = self.len_head(cls_h)
        aux_logits = self.aux_head(h)

        out: dict[str, torch.Tensor] = {
            "gate_logits": gate_logits,
            "aux_logits": aux_logits,
            "len_logits": len_logits,
            "hidden": h,
        }
        if target_slot_pos is not None:
            g_idx = target_slot_pos.unsqueeze(-1).expand(-1, -1, self.d_model)
            h_tgt = h.gather(1, g_idx)
            raw_tgt = self.target_head(h_tgt)
            out["target_logits"] = raw_tgt.view(
                bsz, self.target_slots, self.n_hypotheses, self.out_vocab_size
            ).permute(0, 2, 1, 3).contiguous()

        return out


def compute_v2_encoder_loss(
    outputs: dict[str, torch.Tensor],
    target_chars: torch.Tensor,
    target_len: torch.Tensor,
    target_slot_weights: torch.Tensor,
    aux_targets_full: torch.Tensor,
    aux_weights_full: torch.Tensor,
    label_smoothing: float = 0.02,
    aux_weight: float = 1.0,
    balance_weight: float = 0.30,
    len_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute active-slot weighted Mixture-of-Hypotheses NLL + active aux loss + gate balance."""
    gate_logits = outputs["gate_logits"].float()  # [B, H]
    tgt_logits = outputs["target_logits"].float()  # [B, H, S, V]
    _, n_hyp, n_slots, vocab_out = tgt_logits.shape

    log_pi = F.log_softmax(gate_logits, dim=-1)  # [B, H]
    log_probs = F.log_softmax(tgt_logits, dim=-1)  # [B, H, S, V]
    tgt_exp = target_chars.unsqueeze(1).expand(-1, n_hyp, -1)  # [B, H, S]
    true_logp = log_probs.gather(-1, tgt_exp.unsqueeze(-1)).squeeze(-1)  # [B, H, S]

    ls = float(label_smoothing)
    if ls > 0.0:
        slot_logp = (1.0 - ls) * true_logp + ls * log_probs.mean(dim=-1)
    else:
        slot_logp = true_logp

    w_slot = target_slot_weights.float()  # [B, S]
    seq_logp_active = (slot_logp * w_slot.unsqueeze(1)).sum(dim=-1)  # [B, H]
    w_sum = w_slot.sum(dim=-1).clamp_min(1.0)  # [B]
    mix_nll = (-torch.logsumexp(log_pi + seq_logp_active, dim=-1) / w_sum).mean()

    pi = F.softmax(gate_logits, dim=-1)
    mean_pi = pi.mean(dim=0)
    balance_loss = float(n_hyp) * ((mean_pi - (1.0 / float(n_hyp))) ** 2).sum()

    aw_flat = aux_weights_full.float().view(-1)
    aw_sum = aw_flat.sum()
    if bool((aw_sum > 0.0).item()):
        per_tok_aux = F.cross_entropy(
            outputs["aux_logits"].float().view(-1, vocab_out),
            aux_targets_full.view(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=ls,
        )
        aux_loss = (per_tok_aux * aw_flat).sum() / aw_sum.clamp_min(1.0)
    else:
        aux_loss = mix_nll.new_zeros(())

    len_loss = F.cross_entropy(
        outputs["len_logits"].float(),
        target_len.clamp(0, n_slots),
        label_smoothing=ls,
    )

    total_loss = (
        mix_nll
        + float(aux_weight) * aux_loss
        + float(len_weight) * len_loss
        + float(balance_weight) * balance_loss
    )
    stats = {
        "mix_nll": float(mix_nll.detach().item()),
        "aux_ce": float(aux_loss.detach().item()),
        "len_ce": float(len_loss.detach().item()),
        "gate_bal": float(balance_loss.detach().item()),
    }
    return total_loss, stats


def _log_softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def extract_mixture_candidates(
    gate_logits_1d: torch.Tensor | np.ndarray,
    target_logits_3d: torch.Tensor | np.ndarray,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Extract coherent top-K full words from H=4 mixture distribution in a single pass."""
    g_np = gate_logits_1d.detach().float().cpu().numpy() if isinstance(gate_logits_1d, torch.Tensor) else np.asarray(gate_logits_1d, dtype=np.float32)
    t_np = target_logits_3d.detach().float().cpu().numpy() if isinstance(target_logits_3d, torch.Tensor) else np.asarray(target_logits_3d, dtype=np.float32)

    n_hyp, n_slots, _ = t_np.shape
    t_mod = t_np.copy()
    t_mod[:, 0, STOP_ID] = -1e9  # Non-empty word invariant

    log_pi = _log_softmax_np(g_np, axis=-1)
    lp = _log_softmax_np(t_mod, axis=-1)
    lp_letters = lp[:, :, :26]
    lp_stop = lp[:, :, STOP_ID]

    suffix_stop = np.zeros((n_hyp, n_slots + 1), dtype=np.float64)
    for length in range(n_slots - 1, -1, -1):
        suffix_stop[:, length] = suffix_stop[:, length + 1] + lp_stop[:, length]

    cand_seqs: set[tuple[int, ...]] = set()
    for h in range(n_hyp):
        best_c = np.argmax(lp_letters[h], axis=-1)
        best_lp = lp_letters[h, np.arange(n_slots), best_c]
        pref = np.cumsum(best_lp)
        len_scores = np.array([pref[L - 1] + suffix_stop[h, L] for L in range(1, n_slots + 1)], dtype=np.float64)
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
        h_lps = log_pi + np.sum(lp_letters[:, arr_t, arr_c], axis=1) + suffix_stop[:, L]
        m = float(np.max(h_lps))
        mix_lp = m + math.log(float(np.sum(np.exp(h_lps - m))))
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


def save_encoder_v2_checkpoint(
    path: Path | str,
    model: PureCipherEncoderV2,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save portable V2 checkpoint (primitive config + unwrapped CPU state_dict)."""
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


def load_encoder_v2_checkpoint(
    path: Path | str,
    device: str | torch.device = "cpu",
    weights_only: bool = True,
) -> tuple[PureCipherEncoderV2, dict[str, Any]]:
    """Load portable V2 Pure Encoder checkpoint cleanly on CPU or GPU."""
    ckpt = torch.load(path, map_location=device, weights_only=weights_only)
    cfg = ckpt["model_cfg"]
    assert cfg.get("arch", "pure_encoder_v2") == "pure_encoder_v2", f"Unexpected checkpoint arch: {cfg.get('arch')}"
    model = PureCipherEncoderV2(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt
