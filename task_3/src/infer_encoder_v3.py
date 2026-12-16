"""Fast packed multi-query non-autoregressive inference & TTA for FAQ-compliant Pure Encoder V3."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import pandas as pd
import polars as pl
import torch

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
from task_3.src.metrics import compute_detailed_metrics, validate_submission_task3
from task_3.src.model_encoder_v3 import (
    PureCipherEncoderV3,
    extract_v3_mixture_candidates,
    load_encoder_v3_checkpoint,
)


def _configure_cuda_fastmath(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True


def _make_autocast_ctx(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _estimate_packed_len(sup_pairs: Sequence[tuple[str, str]], q_list: Sequence[tuple[str, str]]) -> int:
    sup_chars = sum(len(a) + len(b) + 2 for a, b in sup_pairs)
    q_chars = 0
    for _, q_inp in q_list:
        q_words = q_inp.strip().split(" ")
        q_chars += sum(len(w) + 2 for w in q_words) + max(0, len(q_words) - 1) * AUX_SLOTS + TARGET_SLOTS + 2
    return 1 + sup_chars + q_chars


@torch.inference_mode()
def predict_v3_tasks(
    model: PureCipherEncoderV3,
    tasks_data: Sequence[tuple[str, Sequence[tuple[str, str]], Sequence[tuple[str, str]]]],
    device: torch.device,
    n_perms: int = 16,
    batch_size: int = 24,
    len_alpha: float = 0.0,
    seed: int = 42,
    use_amp: bool = True,
    log_prefix: str = "[PureEncV3]",
) -> dict[str, dict[str, Any]]:
    """Packed multi-query length-sorted batched Pure Encoder V3 inference + TTA."""
    model.eval()
    agg_dists: dict[str, dict[str, float]] = {}
    q_input_by_rid: dict[str, str] = {}

    perm_sups_store: list[list[list[tuple[str, str]]]] = []
    perm_q_store: list[list[list[tuple[str, str]]]] = []
    descriptors: list[tuple[int, int, int]] = []

    for t_idx, (_tid, sup_pairs, q_list) in enumerate(tasks_data):
        base_sups = list(sup_pairs)
        base_qlist = list(q_list)
        rng = np.random.default_rng(seed + t_idx)
        t_perms: list[list[tuple[str, str]]] = []
        q_perms: list[list[tuple[str, str]]] = []
        for p_idx in range(n_perms):
            if p_idx == 0:
                p_sups = base_sups
                p_qlist = base_qlist
            else:
                order = rng.permutation(len(base_sups))
                p_sups = [base_sups[int(i)] for i in order]
                if len(base_qlist) > 1:
                    q_order = rng.permutation(len(base_qlist))
                    p_qlist = [base_qlist[int(i)] for i in q_order]
                else:
                    p_qlist = base_qlist
            t_perms.append(p_sups)
            q_perms.append(p_qlist)
        perm_sups_store.append(t_perms)
        perm_q_store.append(q_perms)

        for rid, q_inp in base_qlist:
            agg_dists[rid] = defaultdict(float)
            q_input_by_rid[rid] = q_inp

        est_len = _estimate_packed_len(base_sups, base_qlist)
        for p_idx in range(n_perms):
            descriptors.append((est_len, t_idx, p_idx))

    descriptors.sort(key=lambda x: x[0])
    total_episodes = len(descriptors)
    n_batches = (total_episodes + batch_size - 1) // batch_size
    t0 = time.perf_counter()

    with _make_autocast_ctx(device=device, use_amp=use_amp):
        for b_idx, start in enumerate(range(0, total_episodes, batch_size)):
            chunk = descriptors[start : start + batch_size]
            encoded_batch = [
                encode_packed_v3_episode(
                    support_pairs=perm_sups_store[t_idx][p_idx],
                    query_inputs=[q_inp for _, q_inp in perm_q_store[t_idx][p_idx]],
                    query_outputs=None,
                    max_seq_len=model.max_seq_len,
                )
                for _, t_idx, p_idx in chunk
            ]
            batch_t = collate_packed_v3_batch(encoded_batch, max_seq_len=model.max_seq_len, pad_to_multiple=64)
            outputs = model(
                input_ids=batch_t["input_ids"].to(device, non_blocking=True),
                cat_feats=batch_t["cat_feats"].to(device, non_blocking=True),
                counters=batch_t["counters"].to(device, non_blocking=True),
                key_padding_mask=batch_t["key_padding_mask"].to(device, non_blocking=True),
                q_tok_pos=batch_t["q_tok_pos"].to(device, non_blocking=True),
                target_slot_pos=batch_t["target_slot_pos"].to(device, non_blocking=True),
                return_mid=False,
            )
            gate_np = outputs["gate_logits"].detach().float().cpu().numpy()
            tgt_np = outputs["target_logits"].detach().float().cpu().numpy()
            len_np = outputs["len_logits"].detach().float().cpu().numpy()

            for i, (_, t_idx, p_idx) in enumerate(chunk):
                p_qlist = perm_q_store[t_idx][p_idx]
                for q_i, (rid, _) in enumerate(p_qlist):
                    cands = extract_v3_mixture_candidates(
                        gate_np[i, q_i],
                        tgt_np[i, q_i],
                        len_logits_1d=len_np[i, q_i],
                        len_alpha=len_alpha,
                        top_k=10,
                    )
                    for w, prob in cands:
                        agg_dists[rid][w] += float(prob) / float(n_perms)

            if n_batches > 10 and ((b_idx + 1) % 20 == 0 or (b_idx + 1) == n_batches):
                done_ep = min(total_episodes, start + len(chunk))
                dt = time.perf_counter() - t0
                print(f"{log_prefix} {done_ep}/{total_episodes} episodes ({dt:.1f}s)", flush=True)

    out: dict[str, dict[str, Any]] = {}
    for rid, dist in agg_dists.items():
        sorted_cands = sorted(dist.items(), key=lambda x: (-x[1], x[0]))
        if not sorted_cands:
            fallback = q_input_by_rid[rid].strip().split(" ")[-1]
            sorted_cands = [(fallback, 1.0)]
        p1 = sorted_cands[0][0]
        p2 = sorted_cands[1][0] if len(sorted_cands) > 1 else p1
        out[rid] = {
            "pred_1": p1,
            "pred_2": p2,
            "candidates": [[w, round(float(p), 6)] for w, p in sorted_cands[:10]],
        }
    return out


@torch.inference_mode()
def evaluate_encoder_v3_val(
    model: PureCipherEncoderV3,
    train_df: pl.DataFrame,
    folds_df: pl.DataFrame,
    val_fold: int,
    device: torch.device,
    fast_val: bool = False,
    n_perms: int = 1,
    batch_size: int = 24,
    len_alpha: float = 0.0,
    seed: int = 42,
    fingerprints_df: pl.DataFrame | None = None,
    use_amp: bool = True,
    max_tasks: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate exact Accuracy@1 & Accuracy@2 on validation fold (6 supports -> 5 packed queries)."""
    _configure_cuda_fastmath(device)
    was_training = model.training
    model.eval()

    if fast_val:
        val_tids = folds_df.filter((pl.col("fold") == val_fold) & pl.col("is_fast_val"))["task_id"].to_list()
        if not val_tids:
            val_tids = sorted(folds_df.filter(pl.col("fold") == val_fold)["task_id"].to_list())[:400]
    else:
        val_tids = folds_df.filter(pl.col("fold") == val_fold)["task_id"].to_list()
    val_tids = sorted(val_tids)
    if max_tasks is not None:
        val_tids = val_tids[:max_tasks]

    sub_df = train_df.filter(pl.col("task_id").is_in(val_tids)).sort(["task_id", "row_id"])
    by_task: dict[str, dict[int, tuple[str, str, str]]] = defaultdict(dict)
    for tid, rid, inp, out in zip(
        sub_df["task_id"].to_list(),
        sub_df["row_id"].to_list(),
        sub_df["input"].to_list(),
        sub_df["output"].to_list(),
    ):
        by_task[tid][int(rid.split("_")[1])] = (rid, inp, out)

    sorted_tids = sorted(by_task.keys())
    q_indices = list(config.TRAIN_QUERY_INDICES)
    tasks_data = [
        (
            tid,
            [(by_task[tid][i][1], by_task[tid][i][2]) for i in range(config.TEST_T_N_SUPPORT)],
            [(by_task[tid][q_i][0], by_task[tid][q_i][1]) for q_i in q_indices],
        )
        for tid in sorted_tids
    ]

    batched_res = predict_v3_tasks(
        model=model,
        tasks_data=tasks_data,
        device=device,
        n_perms=n_perms,
        batch_size=batch_size,
        len_alpha=len_alpha,
        seed=seed,
        use_amp=use_amp,
        log_prefix=f"[PureEncV3 Val f{val_fold}]",
    )

    rows_out: list[dict[str, Any]] = []
    cands_out: list[dict[str, Any]] = []
    for tid in sorted_tids:
        rows_map = by_task[tid]
        for q_i in q_indices:
            rid, q_inp, q_out = rows_map[q_i]
            pred_dict = batched_res[rid]
            y_true = q_out.strip().split(" ")[-1]
            q_len = len(q_inp.strip().split(" "))
            rows_out.append(
                {
                    "task_id": tid,
                    "row_id": rid,
                    "query_len": q_len,
                    "y_true": y_true,
                    "pred_1": pred_dict["pred_1"],
                    "pred_2": pred_dict["pred_2"],
                }
            )
            cands_out.append(
                {
                    "task_id": tid,
                    "row_id": rid,
                    "y_true": y_true,
                    "candidates": pred_dict["candidates"],
                }
            )

    oof_df = pd.DataFrame(rows_out)
    metrics = compute_detailed_metrics(
        y_true=oof_df["y_true"].tolist(),
        pred_1=oof_df["pred_1"].tolist(),
        pred_2=oof_df["pred_2"].tolist(),
        query_lens=oof_df["query_len"].to_numpy(),
        fingerprints_df=fingerprints_df,
        task_ids=oof_df["task_id"].tolist(),
    )

    if was_training:
        model.train()
    return metrics, oof_df, cands_out


def run_encoder_v3_test_inference(
    ckpts: Sequence[Path],
    weights: Sequence[float],
    device: torch.device,
    n_perms: int = 16,
    batch_size: int = 24,
    len_alpha: float = 0.0,
    seed: int = 42,
    out_sub_path: Path | None = None,
    out_cands_path: Path | None = None,
    use_amp: bool = True,
    max_tasks: int | None = None,
) -> pd.DataFrame:
    """Run FAQ-compliant Pure Encoder V3 packed multi-query inference on test.csv."""
    _configure_cuda_fastmath(device)
    train_df = pl.read_csv(config.TRAIN_PATH)
    test_df = pl.read_csv(config.TEST_PATH)
    sample_sub = pd.read_csv(config.SAMPLE_SUB_PATH)

    sup_by_task: dict[str, list[tuple[str, str]]] = defaultdict(list)
    te_sup = test_df.filter(pl.col("role") == "support").sort(["task_id", "row_id"])
    for tid, inp, out in zip(te_sup["task_id"].to_list(), te_sup["input"].to_list(), te_sup["output"].to_list()):
        sup_by_task[tid].append((inp, out))

    tr_tids_in_test = test_df.filter(pl.col("task_id").str.starts_with("TR"))["task_id"].unique().to_list()
    if tr_tids_in_test:
        tr_sup = train_df.filter(pl.col("task_id").is_in(tr_tids_in_test)).sort(["task_id", "row_id"])
        for tid, inp, out in zip(tr_sup["task_id"].to_list(), tr_sup["input"].to_list(), tr_sup["output"].to_list()):
            sup_by_task[tid].append((inp, out))

    te_q = test_df.filter(pl.col("role") == "query").sort(["task_id", "row_id"])
    q_by_task: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tid, rid, inp in zip(te_q["task_id"].to_list(), te_q["row_id"].to_list(), te_q["input"].to_list()):
        q_by_task[tid].append((rid, inp))

    sorted_tids = sorted(q_by_task.keys())
    if max_tasks is not None:
        sorted_tids = sorted_tids[:max_tasks]

    active_rids = [rid for tid in sorted_tids for rid, _ in q_by_task[tid]]
    row_dists: dict[str, dict[str, float]] = {rid: defaultdict(float) for rid in active_rids}

    w_sum = float(sum(weights))
    norm_weights = [float(w) / w_sum for w in weights]
    tasks_data = [(tid, sup_by_task[tid], q_by_task[tid]) for tid in sorted_tids]

    for m_idx, (ckpt_path, mw) in enumerate(zip(ckpts, norm_weights)):
        model, _ = load_encoder_v3_checkpoint(ckpt_path, device=device)
        batched_res = predict_v3_tasks(
            model=model,
            tasks_data=tasks_data,
            device=device,
            n_perms=n_perms,
            batch_size=batch_size,
            len_alpha=len_alpha,
            seed=seed + m_idx * 100000,
            use_amp=use_amp,
            log_prefix=f"[PureEncV3 Test ckpt {m_idx+1}/{len(ckpts)}]",
        )
        for rid, pred_dict in batched_res.items():
            for word, prob in pred_dict["candidates"]:
                row_dists[rid][word] += mw * float(prob)

    cand_rows: list[dict[str, Any]] = []
    target_rids = sample_sub["row_id"].tolist() if max_tasks is None else active_rids
    sub_rows: list[dict[str, str]] = []
    for rid in target_rids:
        sorted_c = sorted(row_dists[rid].items(), key=lambda x: (-x[1], x[0]))
        if not sorted_c:
            sorted_c = [("ora", 1.0)]
        p1 = sorted_c[0][0]
        p2 = sorted_c[1][0] if len(sorted_c) > 1 else p1
        sub_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
        cand_rows.append({"row_id": rid, "candidates": [[w, round(float(p), 6)] for w, p in sorted_c[:10]]})

    sub_df = pd.DataFrame(sub_rows)
    if max_tasks is None:
        val_diag = validate_submission_task3(sub_df, sample_sub)
        print("Submission validation passed:", val_diag)
        if out_sub_path is not None:
            out_sub_path.parent.mkdir(parents=True, exist_ok=True)
            sub_df.to_csv(out_sub_path, index=False)
            print(f"Saved submission CSV: {out_sub_path}")

    if out_cands_path is not None:
        out_cands_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_cands_path, "w", encoding="utf-8") as f:
            for rec in cand_rows:
                f.write(json.dumps(rec) + "\n")
        print(f"Saved candidate posteriors JSONL: {out_cands_path}")

    return sub_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 3 Pure Encoder V3 Packed Inference")
    p.add_argument("--mode", choices=["val", "test"], required=True)
    p.add_argument("--ckpts", nargs="+", required=True, help="One or more portable V3 .pt checkpoints")
    p.add_argument("--weights", nargs="*", type=float, default=None, help="Optional checkpoint weights")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--fast-val", action="store_true")
    p.add_argument("--n-perms", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--len-alpha", type=float, default=0.0)
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--out-oof", type=str, default=None)
    p.add_argument("--out-sub", type=str, default=None)
    p.add_argument("--out-cands", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    _configure_cuda_fastmath(device)
    use_amp = not args.no_amp
    ckpts = [Path(p) for p in args.ckpts]
    weights = args.weights if args.weights else [1.0] * len(ckpts)
    assert len(weights) == len(ckpts), "weights length must match ckpts length"

    if args.mode == "val":
        train_df = pl.read_csv(config.TRAIN_PATH)
        folds_df = pl.read_parquet(config.FOLDS_PATH)
        fp_df = pl.read_parquet(config.FINGERPRINTS_PATH) if config.FINGERPRINTS_PATH.exists() else None

        if len(ckpts) == 1:
            model, _ = load_encoder_v3_checkpoint(ckpts[0], device=device)
            metrics, oof_df, cands_out = evaluate_encoder_v3_val(
                model=model,
                train_df=train_df,
                folds_df=folds_df,
                val_fold=args.val_fold,
                device=device,
                fast_val=args.fast_val,
                n_perms=args.n_perms,
                batch_size=args.batch_size,
                len_alpha=args.len_alpha,
                seed=args.seed,
                fingerprints_df=fp_df,
                use_amp=use_amp,
                max_tasks=args.max_tasks,
            )
        else:
            if args.fast_val:
                val_tids = folds_df.filter((pl.col("fold") == args.val_fold) & pl.col("is_fast_val"))["task_id"].to_list()
            else:
                val_tids = folds_df.filter(pl.col("fold") == args.val_fold)["task_id"].to_list()
            val_tids = sorted(val_tids)
            if args.max_tasks is not None:
                val_tids = val_tids[: args.max_tasks]

            sub_df = train_df.filter(pl.col("task_id").is_in(val_tids)).sort(["task_id", "row_id"])
            by_task: dict[str, dict[int, tuple[str, str, str]]] = defaultdict(dict)
            for tid, rid, inp, out in zip(
                sub_df["task_id"].to_list(),
                sub_df["row_id"].to_list(),
                sub_df["input"].to_list(),
                sub_df["output"].to_list(),
            ):
                by_task[tid][int(rid.split("_")[1])] = (rid, inp, out)

            sorted_tids = sorted(by_task.keys())
            q_indices = list(config.TRAIN_QUERY_INDICES)
            tasks_data = [
                (
                    tid,
                    [(by_task[tid][i][1], by_task[tid][i][2]) for i in range(config.TEST_T_N_SUPPORT)],
                    [(by_task[tid][q_i][0], by_task[tid][q_i][1]) for q_i in q_indices],
                )
                for tid in sorted_tids
            ]

            w_sum = float(sum(weights))
            norm_w = [float(w) / w_sum for w in weights]
            agg_row_dists: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            row_meta: dict[str, tuple[str, int, str]] = {}

            for m_idx, (ckpt_path, mw) in enumerate(zip(ckpts, norm_w)):
                model, _ = load_encoder_v3_checkpoint(ckpt_path, device=device)
                batched_res = predict_v3_tasks(
                    model=model,
                    tasks_data=tasks_data,
                    device=device,
                    n_perms=args.n_perms,
                    batch_size=args.batch_size,
                    len_alpha=args.len_alpha,
                    seed=args.seed + m_idx * 100000,
                    use_amp=use_amp,
                    log_prefix=f"[PureEncV3 Val ckpt {m_idx+1}/{len(ckpts)}]",
                )
                for tid in sorted_tids:
                    for q_i in q_indices:
                        rid, q_inp, q_out = by_task[tid][q_i]
                        row_meta[rid] = (tid, len(q_inp.strip().split(" ")), q_out.strip().split(" ")[-1])
                        for w, prob in batched_res[rid]["candidates"]:
                            agg_row_dists[rid][w] += mw * float(prob)

            rows_out = []
            cands_out = []
            for tid in sorted_tids:
                for q_i in q_indices:
                    rid = by_task[tid][q_i][0]
                    t_tid, q_len, y_true = row_meta[rid]
                    sc = sorted(agg_row_dists[rid].items(), key=lambda x: (-x[1], x[0]))
                    p1 = sc[0][0]
                    p2 = sc[1][0] if len(sc) > 1 else p1
                    rows_out.append(
                        {"task_id": t_tid, "row_id": rid, "query_len": q_len, "y_true": y_true, "pred_1": p1, "pred_2": p2}
                    )
                    cands_out.append(
                        {"task_id": t_tid, "row_id": rid, "y_true": y_true, "candidates": [[w, round(float(p), 6)] for w, p in sc[:10]]}
                    )
            oof_df = pd.DataFrame(rows_out)
            metrics = compute_detailed_metrics(
                y_true=oof_df["y_true"].tolist(),
                pred_1=oof_df["pred_1"].tolist(),
                pred_2=oof_df["pred_2"].tolist(),
                query_lens=oof_df["query_len"].to_numpy(),
                fingerprints_df=fp_df,
                task_ids=oof_df["task_id"].tolist(),
            )

        print("PureEncoderV3 Validation Metrics:", json.dumps(metrics, indent=2))
        if args.out_oof:
            out_p = Path(args.out_oof)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            oof_df.to_parquet(out_p, index=False)
            print(f"Saved OOF parquet: {out_p}")
        if args.out_cands:
            cands_p = Path(args.out_cands)
            cands_p.parent.mkdir(parents=True, exist_ok=True)
            with open(cands_p, "w", encoding="utf-8") as f:
                for rec in cands_out:
                    f.write(json.dumps(rec) + "\n")
            print(f"Saved OOF candidates JSONL: {cands_p}")
    else:
        run_encoder_v3_test_inference(
            ckpts=ckpts,
            weights=weights,
            device=device,
            n_perms=args.n_perms,
            batch_size=args.batch_size,
            len_alpha=args.len_alpha,
            seed=args.seed,
            out_sub_path=Path(args.out_sub) if args.out_sub else None,
            out_cands_path=Path(args.out_cands) if args.out_cands else None,
            use_amp=use_amp,
            max_tasks=args.max_tasks,
        )


if __name__ == "__main__":
    main()
