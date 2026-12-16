"""Length-bucketed GPU/DDP trainer for FAQ-compliant Packed Multi-Query Pure Encoder V3."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_3.src import config
from task_3.src.features_encoder_v3 import (
    AUX_SLOTS,
    TARGET_SLOTS,
    collate_packed_v3_batch,
    encode_packed_v3_episode,
)
from task_3.src.infer_encoder_v3 import evaluate_encoder_v3_val
from task_3.src.model_encoder_v3 import (
    ENC_V3_PRESETS,
    PureCipherEncoderV3,
    compute_v3_encoder_loss,
    make_encoder_v3_config,
    save_encoder_v3_checkpoint,
)


def _truncate_pair_at_word_boundary(
    inp: str,
    out: str,
    rng: np.random.Generator,
) -> tuple[str, str]:
    """Legal FAQ #13 truncation at a random word boundary k in 1..len(words)."""
    iw = inp.strip().split(" ")
    ow = out.strip().split(" ")
    k = int(rng.integers(1, len(iw) + 1))
    return " ".join(iw[:k]), " ".join(ow[:k])


class PackedEncoderV3TrainDataset(Dataset):
    """Samples packed multi-query FAQ-compliant V3 episodes across T and TR support regimes."""

    def __init__(
        self,
        task_ids: list[str],
        supports_by_task: dict[str, list[tuple[str, str]]],
        queries_by_task: dict[str, list[tuple[str, str]]],
        samples_per_task: int = 1,
        max_seq_len: int = 2560,
        seed: int = 42,
    ) -> None:
        self.task_ids = list(task_ids)
        self.supports_by_task = supports_by_task
        self.queries_by_task = queries_by_task
        self.samples_per_task = max(1, int(samples_per_task))
        self.max_seq_len = int(max_seq_len)
        self.seed = int(seed)
        self.epoch = 0

        self.approx_lengths: list[int] = []
        for tid in self.task_ids:
            all_rows = self.supports_by_task[tid] + self.queries_by_task[tid]
            n_r = max(1, len(all_rows))
            mean_sup_c = sum(len(a) + len(b) + 2 for a, b in all_rows) / n_r
            mean_q_c = sum(len(a) + len(a.strip().split(" ")) * AUX_SLOTS + TARGET_SLOTS for a, _ in all_rows) / n_r
            est = int(round(6.6 * mean_sup_c + 4.8 * mean_q_c))
            for _ in range(self.samples_per_task):
                self.approx_lengths.append(est)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.task_ids) * self.samples_per_task

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t_idx = idx // self.samples_per_task
        tid = self.task_ids[t_idx]
        combined = list(self.supports_by_task[tid]) + list(self.queries_by_task[tid])

        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        perm_all = [combined[int(i)] for i in rng.permutation(len(combined))]
        p = float(rng.random())

        if p < 0.65:
            # 65%: test_T mirror (6 supports -> 5 queries; 25% legal word-boundary prefix truncation)
            k_sup, k_qry = 6, 5
            chosen_sups = perm_all[:k_sup]
            raw_q = perm_all[k_sup : k_sup + k_qry]
            chosen_q: list[tuple[str, str]] = []
            for q_in, q_out in raw_q:
                if float(rng.random()) < 0.25:
                    chosen_q.append(_truncate_pair_at_word_boundary(q_in, q_out, rng))
                else:
                    chosen_q.append((q_in, q_out))
        elif p < 0.80:
            # 15%: all 13 rows packed (6 supports -> 7 queries)
            k_sup = 6
            chosen_sups = perm_all[:k_sup]
            chosen_q = perm_all[k_sup:]
        elif p < 0.95:
            # 15%: test_TR mirror (8..12 supports -> up to 3 queries)
            k_sup = int(rng.integers(8, min(13, len(perm_all))))
            chosen_sups = perm_all[:k_sup]
            k_qry = min(3, len(perm_all) - k_sup)
            chosen_q = perm_all[k_sup : k_sup + k_qry]
        else:
            # 5%: single-query robustness
            k_sup = 6
            chosen_sups = perm_all[:k_sup]
            q_in, q_out = perm_all[k_sup]
            if float(rng.random()) < 0.30:
                q_in, q_out = _truncate_pair_at_word_boundary(q_in, q_out, rng)
            chosen_q = [(q_in, q_out)]

        return encode_packed_v3_episode(
            support_pairs=chosen_sups,
            query_inputs=[q[0] for q in chosen_q],
            query_outputs=[q[1] for q in chosen_q],
            max_seq_len=self.max_seq_len,
        )


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Shuffled length-bucketed batch sampler keeping padding minimal and DDP balanced."""

    def __init__(
        self,
        approx_lengths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        num_replicas: int = 1,
        rank: int = 0,
        noise_std: float = 64.0,
    ) -> None:
        self.approx_lengths = np.asarray(approx_lengths, dtype=np.float64)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.noise_std = float(noise_std)
        self.epoch = 0

        total_batches = (len(self.approx_lengths) + self.batch_size - 1) // self.batch_size
        self.batches_per_replica = max(1, math.ceil(total_batches / self.num_replicas))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.batches_per_replica

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 9973)
        keys = self.approx_lengths + rng.normal(0.0, self.noise_std, size=len(self.approx_lengths))
        order = np.argsort(keys, kind="mergesort")
        batches = [
            order[s : s + self.batch_size].tolist()
            for s in range(0, len(order), self.batch_size)
        ]
        perm_b = rng.permutation(len(batches))
        shuffled = [batches[int(i)] for i in perm_b]

        need = self.batches_per_replica * self.num_replicas
        while len(shuffled) < need:
            shuffled.append(shuffled[len(shuffled) % len(batches)])

        yield from shuffled[self.rank : need : self.num_replicas]


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)


def get_cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.05) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def load_grouped_train_data(
    train_df: pl.DataFrame,
    task_ids_filter: set[str] | None = None,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    df = train_df.filter(pl.col("task_id").is_in(list(task_ids_filter))) if task_ids_filter is not None else train_df
    df = df.sort(["task_id", "row_id"])
    supports: dict[str, list[tuple[str, str]]] = defaultdict(list)
    queries: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tid, rid, inp, out in zip(df["task_id"].to_list(), df["row_id"].to_list(), df["input"].to_list(), df["output"].to_list()):
        idx = int(rid.split("_")[1])
        if idx <= 7:
            supports[tid].append((inp, out))
        else:
            queries[tid].append((inp, out))
    return dict(supports), dict(queries)


def _probe_cuda_1d_efficient_attention(
    raw_model: PureCipherEncoderV3,
    device: torch.device,
    amp_dtype: torch.dtype,
    dropout_p: float,
    is_main: bool,
) -> None:
    if device.type != "cuda" or not hasattr(torch.nn, "attention"):
        return
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q = torch.randn(2, raw_model.n_heads, 64, raw_model.head_dim, device=device, dtype=amp_dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        bias_1d = torch.zeros((2, 1, 1, 64), device=device, dtype=amp_dtype)

        def _can_run(dp: float) -> bool:
            try:
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_1d, dropout_p=dp, is_causal=False)
                return True
            except RuntimeError:
                return False

        if _can_run(dropout_p):
            if is_main:
                print(f"[SDPA] Verified 1D CUTLASS EFFICIENT_ATTENTION active (dropout={dropout_p})", flush=True)
        elif dropout_p > 0.0 and _can_run(0.0):
            for blk in raw_model.blocks:
                blk.attn.dropout = 0.0
            for hblk in raw_model.target_head.blocks:
                hblk.dropout = 0.0
            if is_main:
                print(
                    f"[SDPA] Disabled attn dropout ({dropout_p} -> 0.0) to unlock CUTLASS EFFICIENT_ATTENTION "
                    "(emb/resid/conv/mlp dropout preserved)",
                    flush=True,
                )
        elif is_main:
            print("[SDPA] Warning: EFFICIENT_ATTENTION 1D probe failed; using default SDPA backend.", flush=True)
    except Exception as exc:
        if is_main:
            print(f"[SDPA] Probe skipped ({exc})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 100% FAQ-Compliant Packed Pure Encoder V3")
    p.add_argument("--variant", choices=["transformer", "conformer"], default="conformer")
    p.add_argument("--preset", choices=list(ENC_V3_PRESETS.keys()), default="small")
    p.add_argument("--val-fold", type=int, default=0, help="Validation fold (0..4, or -1 for all train tasks)")
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--samples-per-task", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--dropout", type=float, default=0.04)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--n-hypotheses", type=int, default=8)
    p.add_argument("--aux-weight", type=float, default=0.80)
    p.add_argument("--balance-weight", type=float, default=0.25)
    p.add_argument("--len-weight", type=float, default=0.15)
    p.add_argument("--mid-weight", type=float, default=0.25)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-len", type=int, default=2560)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--val-n-perms", type=int, default=1)
    p.add_argument("--val-batch-size", type=int, default=24)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--soft-aux-feedback", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--save-dir", type=str, default=str(config.MODELS_DIR / "enc_v3_conf_small_f0"))
    p.add_argument("--backup-dir", type=str, default=None)
    p.add_argument("--backup-last-every", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-train-tasks", type=int, default=None)
    p.add_argument("--max-val-tasks", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    seed_everything(args.seed + rank)
    is_main = rank == 0

    if args.device == "auto":
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_enabled and (amp_dtype == torch.float16)

    save_dir = Path(args.save_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pl.read_parquet(config.FOLDS_PATH)
    train_df = pl.read_csv(config.TRAIN_PATH)
    fp_df = pl.read_parquet(config.FINGERPRINTS_PATH) if config.FINGERPRINTS_PATH.exists() else None

    if args.val_fold < 0:
        train_tids = sorted(folds_df["task_id"].to_list())
        val_fast_tids: list[str] = []
    else:
        train_tids = sorted(folds_df.filter(pl.col("fold") != args.val_fold)["task_id"].to_list())
        val_fast_tids = sorted(
            folds_df.filter((pl.col("fold") == args.val_fold) & pl.col("is_fast_val"))["task_id"].to_list()
        )
        if not val_fast_tids:
            val_fast_tids = sorted(folds_df.filter(pl.col("fold") == args.val_fold)["task_id"].to_list())[:400]

    if args.max_train_tasks is not None:
        train_tids = train_tids[: args.max_train_tasks]
    if args.max_val_tasks is not None:
        val_fast_tids = val_fast_tids[: args.max_val_tasks]

    train_supports, train_queries = load_grouped_train_data(train_df, set(train_tids))
    dataset = PackedEncoderV3TrainDataset(
        task_ids=train_tids,
        supports_by_task=train_supports,
        queries_by_task=train_queries,
        samples_per_task=args.samples_per_task,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    batch_sampler = LengthBucketBatchSampler(
        approx_lengths=dataset.approx_lengths,
        batch_size=args.batch_size,
        seed=args.seed,
        num_replicas=world_size,
        rank=rank,
    )
    # No persistent_workers=True: dataset.set_epoch(epoch) updates epoch RNG in newly forked workers
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: collate_packed_v3_batch(b, max_seq_len=args.max_seq_len, pad_to_multiple=64),
    )

    model_cfg = make_encoder_v3_config(
        preset=args.preset,
        variant=args.variant,
        dropout=args.dropout,
        n_hypotheses=args.n_hypotheses,
        max_seq_len=args.max_seq_len,
        soft_aux_feedback=args.soft_aux_feedback,
    )
    raw_model = PureCipherEncoderV3(model_cfg).to(device)
    if amp_enabled:
        _probe_cuda_1d_efficient_attention(
            raw_model=raw_model,
            device=device,
            amp_dtype=amp_dtype,
            dropout_p=args.dropout,
            is_main=is_main,
        )

    optimizer = build_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(round(args.warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: get_cosine_lr_multiplier(s, warmup_steps=warmup_steps, total_steps=total_steps),
    )

    start_epoch = 0
    best_acc2 = -1.0
    best_loss = float("inf")
    last_ckpt_path = save_dir / "last.pt"
    best_ckpt_path = save_dir / "best.pt"
    history: list[dict[str, Any]] = []

    resume_src: Path | None = None
    if args.resume:
        if last_ckpt_path.exists():
            resume_src = last_ckpt_path
        elif backup_dir is not None and (backup_dir / "last.pt").exists():
            resume_src = backup_dir / "last.pt"

    if resume_src is not None:
        ckpt = torch.load(resume_src, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if use_scaler and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_acc2 = float(ckpt.get("best_acc2", -1.0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        for h_cand in [save_dir / "train_history.json", (backup_dir / "train_history.json") if backup_dir else None]:
            if h_cand is not None and h_cand.exists():
                history = json.loads(h_cand.read_text(encoding="utf-8"))[:start_epoch]
                break
        if is_main:
            print(f"[Resume] Loaded {resume_src} at epoch={start_epoch}, best_acc2={best_acc2:.5f}", flush=True)

    train_model: torch.nn.Module = raw_model
    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.cache_size_limit = 64
        train_model = torch.compile(raw_model, dynamic=True)
        if is_main:
            print("[Compile] Enabled torch.compile(dynamic=True, cache_size_limit=64)", flush=True)

    ddp_model: torch.nn.Module = DDP(train_model, device_ids=[local_rank]) if is_ddp else train_model
    eff_eval_every = 0 if (args.val_fold < 0 or len(val_fast_tids) == 0) else args.eval_every

    if is_main:
        print(
            f"[Train Pure-Encoder V3 Packed FAQ-Compliant] variant={args.variant} preset={args.preset} "
            f"soft_fb={args.soft_aux_feedback} params={raw_model.count_parameters()/1e6:.2f}M H={args.n_hypotheses} "
            f"val_fold={args.val_fold} train_episodes={len(dataset)} val_tasks={len(val_fast_tids)} "
            f"lr={args.lr} dropout={args.dropout} wd={args.weight_decay} ls={args.label_smoothing} "
            f"device={device} amp={amp_dtype if amp_enabled else 'fp32'} world_size={world_size}",
            flush=True,
        )

    val_df_slice = train_df.filter(pl.col("task_id").is_in(val_fast_tids)) if val_fast_tids else None
    val_folds_slice = (
        pl.DataFrame(
            {
                "task_id": val_fast_tids,
                "fold": [args.val_fold] * len(val_fast_tids),
                "is_fast_val": [True] * len(val_fast_tids),
            }
        )
        if val_fast_tids
        else None
    )

    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        dataset.set_epoch(epoch)
        batch_sampler.set_epoch(epoch)

        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)
        sum_tot = 0.0
        sum_mix = 0.0
        sum_aux = 0.0
        sum_len = 0.0
        sum_bal = 0.0
        sum_mid = 0.0
        sum_fb = 0.0
        n_batches_run = 0

        for step_idx, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            cat_feats = batch["cat_feats"].to(device, non_blocking=True)
            counters = batch["counters"].to(device, non_blocking=True)
            key_padding_mask = batch["key_padding_mask"].to(device, non_blocking=True)
            query_valid_mask = batch["query_valid_mask"].to(device, non_blocking=True)
            q_tok_pos = batch["q_tok_pos"].to(device, non_blocking=True)
            target_slot_pos = batch["target_slot_pos"].to(device, non_blocking=True)
            target_chars = batch["target_chars"].to(device, non_blocking=True)
            target_len = batch["target_len"].to(device, non_blocking=True)
            target_active_mask = batch["target_active_mask"].to(device, non_blocking=True)
            aux_targets_full = batch["aux_targets_full"].to(device, non_blocking=True)
            aux_mask_full = batch["aux_mask_full"].to(device, non_blocking=True)

            is_accum_boundary = ((step_idx + 1) % args.grad_accum == 0) or ((step_idx + 1) == len(loader))
            sync_ctx = ddp_model.no_sync() if (is_ddp and not is_accum_boundary) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    outputs = ddp_model(
                        input_ids=input_ids,
                        cat_feats=cat_feats,
                        counters=counters,
                        key_padding_mask=key_padding_mask,
                        q_tok_pos=q_tok_pos,
                        target_slot_pos=target_slot_pos,
                        return_mid=True,
                    )
                    loss, lstats = compute_v3_encoder_loss(
                        outputs=outputs,
                        target_chars=target_chars,
                        target_len=target_len,
                        target_active_mask=target_active_mask,
                        query_valid_mask=query_valid_mask,
                        aux_targets_full=aux_targets_full,
                        aux_mask_full=aux_mask_full,
                        label_smoothing=args.label_smoothing,
                        aux_weight=args.aux_weight,
                        balance_weight=args.balance_weight,
                        len_weight=args.len_weight,
                        mid_weight=args.mid_weight,
                    )

                sum_tot += float(loss.detach().item())
                sum_mix += lstats["mix_nll"]
                sum_aux += lstats["aux_ce"]
                sum_len += lstats["len_ce"]
                sum_bal += lstats["gate_bal"]
                sum_mid += lstats["mid_nll"]
                sum_fb += lstats.get("fb_aux_ce", 0.0)
                n_batches_run += 1

                scaled_loss = loss / float(args.grad_accum)
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if is_main and args.log_every > 0 and ((step_idx + 1) % args.log_every == 0):
                el = time.perf_counter() - t0
                tot_b = len(loader)
                eta = el * (tot_b - (step_idx + 1)) / max(1, step_idx + 1)
                print(
                    f"  [Ep {epoch + 1}/{args.epochs}] step {step_idx + 1}/{tot_b} "
                    f"({100.0 * (step_idx + 1) / max(1, tot_b):.0f}%) "
                    f"loss={sum_tot / n_batches_run:.4f} mix={sum_mix / n_batches_run:.4f} "
                    f"elapsed={el:.0f}s eta={eta:.0f}s",
                    flush=True,
                )

            if is_accum_boundary:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                step_taken = True
                if use_scaler:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    step_taken = scaler.get_scale() >= scale_before
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step_taken:
                    scheduler.step()

        if is_ddp:
            stats_t = torch.tensor(
                [sum_tot, sum_mix, sum_aux, sum_len, sum_bal, sum_mid, sum_fb, float(n_batches_run)],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            denom = max(1.0, float(stats_t[7].item()))
            avg_tot = float(stats_t[0].item() / denom)
            avg_mix = float(stats_t[1].item() / denom)
            avg_aux = float(stats_t[2].item() / denom)
            avg_len = float(stats_t[3].item() / denom)
            avg_bal = float(stats_t[4].item() / denom)
            avg_mid = float(stats_t[5].item() / denom)
            avg_fb = float(stats_t[6].item() / denom)
        else:
            denom = float(max(1, n_batches_run))
            avg_tot = sum_tot / denom
            avg_mix = sum_mix / denom
            avg_aux = sum_aux / denom
            avg_len = sum_len / denom
            avg_bal = sum_bal / denom
            avg_mid = sum_mid / denom
            avg_fb = sum_fb / denom

        dt_train = time.perf_counter() - t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        row_log: dict[str, Any] = {
            "epoch": epoch + 1,
            "train_loss": round(avg_tot, 5),
            "mix_nll": round(avg_mix, 5),
            "aux_ce": round(avg_aux, 5),
            "len_ce": round(avg_len, 5),
            "gate_bal": round(avg_bal, 5),
            "mid_nll": round(avg_mid, 5),
            "lr": round(cur_lr, 8),
            "train_sec": round(dt_train, 2),
        }
        if args.soft_aux_feedback:
            row_log["fb_aux_ce"] = round(avg_fb, 5)

        should_eval = eff_eval_every > 0 and (((epoch + 1) % eff_eval_every == 0) or ((epoch + 1) == args.epochs))
        if is_main:
            if should_eval and val_df_slice is not None and val_folds_slice is not None:
                t_val = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                metrics, _, _ = evaluate_encoder_v3_val(
                    model=raw_model,
                    train_df=val_df_slice,
                    folds_df=val_folds_slice,
                    val_fold=args.val_fold,
                    device=device,
                    fast_val=True,
                    n_perms=args.val_n_perms,
                    batch_size=args.val_batch_size,
                    seed=args.seed,
                    fingerprints_df=fp_df,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                dt_val = time.perf_counter() - t_val
                row_log["val_acc1"] = round(float(metrics["acc1"]), 5)
                row_log["val_acc2"] = round(float(metrics["acc2"]), 5)
                row_log["gain_at_2"] = round(float(metrics["gain_at_2"]), 5)
                row_log["val_sec"] = round(dt_val, 2)

                if float(metrics["acc2"]) > best_acc2:
                    best_acc2 = float(metrics["acc2"])
                    save_encoder_v3_checkpoint(
                        best_ckpt_path,
                        raw_model,
                        extra={
                            "epoch": int(epoch + 1),
                            "val_fold": int(args.val_fold),
                            "val_acc1": float(metrics["acc1"]),
                            "val_acc2": float(metrics["acc2"]),
                            "train_loss": float(avg_tot),
                        },
                    )
                    row_log["saved_best"] = True
            elif eff_eval_every == 0 and avg_tot < best_loss:
                best_loss = avg_tot
                save_encoder_v3_checkpoint(
                    best_ckpt_path,
                    raw_model,
                    extra={
                        "epoch": int(epoch + 1),
                        "val_fold": int(args.val_fold),
                        "train_loss": float(avg_tot),
                    },
                )
                row_log["saved_best"] = True

            torch.save(
                {
                    "epoch": int(epoch),
                    "model_cfg": dict(raw_model.cfg),
                    "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if use_scaler else None,
                    "best_acc2": float(best_acc2),
                    "best_loss": float(best_loss),
                },
                last_ckpt_path,
            )

            history.append(row_log)
            hist_file = save_dir / "train_history.json"
            hist_file.write_text(json.dumps(history, indent=2), encoding="utf-8")

            if backup_dir is not None:
                if row_log.get("saved_best") and best_ckpt_path.exists():
                    shutil.copy2(best_ckpt_path, backup_dir / "best.pt")
                    shutil.copy2(hist_file, backup_dir / "train_history.json")
                if (args.backup_last_every > 0 and (epoch + 1) % args.backup_last_every == 0) or (
                    (epoch + 1) == args.epochs
                ):
                    shutil.copy2(last_ckpt_path, backup_dir / "last.pt")
                    shutil.copy2(hist_file, backup_dir / "train_history.json")
                    row_log["backed_up_last"] = True

            print(json.dumps(row_log), flush=True)

        if is_ddp:
            dist.barrier()

    if is_main:
        (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Training complete! Best checkpoint: {best_ckpt_path} (best_acc2={best_acc2:.5f})")

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
