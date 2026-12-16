"""Cross-family candidate posterior blender, weight optimizer, and ensemble CLI for Task 3."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import pandas as pd
import polars as pl

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from task_3.src import config
from task_3.src.metrics import compute_detailed_metrics, validate_submission_task3


def load_cands_jsonl(path: Path | str) -> dict[str, dict[str, float]]:
    """Load `row_id -> {word: probability}` from a candidate posteriors JSONL file."""
    dists: dict[str, dict[str, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            dists[str(rec["row_id"])] = {str(w): float(p) for w, p in rec["candidates"] if float(p) > 0.0}
    return dists


def _temper_dist(dist: dict[str, float], temperature: float) -> dict[str, float]:
    if not dist:
        return {}
    if abs(temperature - 1.0) < 1e-9:
        tot = sum(dist.values())
        return {w: p / tot for w, p in dist.items()} if tot > 0 else {}
    inv_t = 1.0 / max(temperature, 1e-4)
    scaled = {w: (p ** inv_t) for w, p in dist.items() if p > 0.0}
    tot = sum(scaled.values())
    return {w: v / tot for w, v in scaled.items()} if tot > 0 else {}


def blend_row_candidates(
    model_dists: Sequence[dict[str, float]],
    weights: Sequence[float],
    fallback: str = "ora",
    temperature: float = 1.0,
    log_linear: bool = False,
) -> tuple[str, str, list[list[Any]]]:
    """Blend multiple candidate word probability dictionaries for a single row."""
    assert len(model_dists) == len(weights) and len(model_dists) > 0
    w_sum = float(sum(max(0.0, float(w)) for w in weights))
    assert w_sum > 0.0, "Ensemble weights must have positive sum"
    norm_w = [max(0.0, float(w)) / w_sum for w in weights]

    tempered = [_temper_dist(d, temperature) for d in model_dists]
    all_words = sorted({w for d in tempered for w in d})
    if not all_words:
        return fallback, fallback, [[fallback, 1.0]]

    scores: dict[str, float] = {}
    if not log_linear:
        for w in all_words:
            s = 0.0
            for d, mw in zip(tempered, norm_w):
                if mw > 0.0:
                    s += mw * d.get(w, 0.0)
            scores[w] = s
        sorted_c = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        cands = [[w, round(float(p), 6)] for w, p in sorted_c[:10]]
    else:
        eps = 1e-7
        log_scores = {}
        for w in all_words:
            ls = 0.0
            for d, mw in zip(tempered, norm_w):
                if mw > 0.0:
                    ls += mw * math.log(max(d.get(w, 0.0), eps))
            log_scores[w] = ls
        max_ls = max(log_scores.values())
        exp_scores = {w: math.exp(ls - max_ls) for w, ls in log_scores.items()}
        tot = sum(exp_scores.values())
        probs = {w: v / tot for w, v in exp_scores.items()}
        sorted_c = sorted(probs.items(), key=lambda x: (-x[1], x[0]))
        cands = [[w, round(float(p), 6)] for w, p in sorted_c[:10]]

    p1 = sorted_c[0][0]
    p2 = sorted_c[1][0] if len(sorted_c) > 1 else p1
    return p1, p2, cands


def _prebuild_eval_tensors(
    row_ids: Sequence[str],
    y_true: Sequence[str],
    cand_maps: Sequence[dict[str, dict[str, float]]],
    temperature: float = 1.0,
    log_linear: bool = False,
) -> tuple[list[np.ndarray], list[int]]:
    """Precompute per-row [M, K_r] score matrices and ground-truth column indices for ultra-fast search."""
    eps = 1e-7
    mats: list[np.ndarray] = []
    true_cols: list[int] = []
    n_models = len(cand_maps)

    for rid, yt in zip(row_ids, y_true):
        tempered = [_temper_dist(cm.get(rid, {}), temperature) for cm in cand_maps]
        vocab = sorted({w for d in tempered for w in d})
        if not vocab:
            mats.append(np.zeros((n_models, 1), dtype=np.float64))
            true_cols.append(-1)
            continue

        mat = np.zeros((n_models, len(vocab)), dtype=np.float64)
        for m_i, d in enumerate(tempered):
            if d:
                for k_j, w in enumerate(vocab):
                    p = d.get(w, 0.0)
                    mat[m_i, k_j] = math.log(max(p, eps)) if log_linear else p
            elif log_linear:
                mat[m_i, :] = math.log(eps)
        mats.append(mat)
        true_cols.append(vocab.index(yt) if yt in vocab else -1)

    return mats, true_cols


def _score_weights_fast(
    mats: Sequence[np.ndarray],
    true_cols: Sequence[int],
    weights: np.ndarray,
    indices: Sequence[int] | None = None,
) -> tuple[float, float]:
    """Compute exact (acc1, acc2) for weight vector using prebuilt matrices (lexicographic tie-break)."""
    w = weights / max(float(weights.sum()), 1e-12)
    idx_iter = range(len(mats)) if indices is None else indices
    n = 0
    h1 = 0
    h2 = 0
    for r_i in idx_iter:
        n += 1
        tc = true_cols[r_i]
        if tc < 0:
            continue
        scores = w @ mats[r_i]  # [K_r]
        s_true = scores[tc]
        # Count strictly higher scores, plus ties with smaller vocab index (mirrors (-score, word))
        k_len = scores.shape[0]
        rank = 0
        for j in range(k_len):
            if j == tc:
                continue
            sj = scores[j]
            if sj > s_true or (sj == s_true and j < tc):
                rank += 1
                if rank >= 2:
                    break
        if rank == 0:
            h1 += 1
            h2 += 1
        elif rank == 1:
            h2 += 1
    if n == 0:
        return 0.0, 0.0
    return float(h1 / n), float(h2 / n)


def _generate_candidate_weights(n_models: int, seed: int = 42) -> list[np.ndarray]:
    """Generate deterministic simplex candidates: corners, equal, pairs, grid, Dirichlet."""
    rng = np.random.default_rng(seed)
    cands: list[np.ndarray] = []

    for i in range(n_models):
        w = np.zeros(n_models, dtype=np.float64)
        w[i] = 1.0
        cands.append(w)

    if n_models == 1:
        return cands

    cands.append(np.full(n_models, 1.0 / n_models, dtype=np.float64))

    for i in range(n_models):
        for j in range(i + 1, n_models):
            for a in np.linspace(0.05, 0.95, 19):
                w = np.zeros(n_models, dtype=np.float64)
                w[i] = a
                w[j] = 1.0 - a
                cands.append(w)

    if n_models == 3:
        steps = np.linspace(0.0, 1.0, 21)
        for a in steps:
            for b in steps:
                c = 1.0 - a - b
                if c >= -1e-9:
                    cands.append(np.array([a, b, max(0.0, c)], dtype=np.float64))
    elif n_models == 4:
        steps = np.linspace(0.0, 1.0, 11)
        for a in steps:
            for b in steps:
                for c in steps:
                    d = 1.0 - a - b - c
                    if d >= -1e-9:
                        cands.append(np.array([a, b, c, max(0.0, d)], dtype=np.float64))

    for conc in (0.5, 1.0, 2.5):
        for _ in range(400):
            cands.append(rng.dirichlet(np.full(n_models, conc)))

    return cands


def optimize_ensemble_weights(
    mats: Sequence[np.ndarray],
    true_cols: Sequence[int],
    n_models: int,
    indices: Sequence[int] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Optimize simplex weights using deterministic grid + Dirichlet + coordinate refinement."""
    if n_models == 1:
        a1, a2 = _score_weights_fast(mats, true_cols, np.array([1.0]), indices=indices)
        return np.array([1.0], dtype=np.float64), a1, a2

    pool = _generate_candidate_weights(n_models=n_models, seed=seed)
    best_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    best_key = (-1.0, -1.0)

    for w in pool:
        a1, a2 = _score_weights_fast(mats, true_cols, w, indices=indices)
        key = (round(a2, 8), round(a1, 8))
        if key > best_key:
            best_key = key
            best_w = w / w.sum()

    # Coordinate refinement on the simplex
    for delta in (0.04, 0.02, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(n_models):
                for sign in (-1.0, 1.0):
                    cand = best_w.copy()
                    cand[i] += sign * delta
                    if cand[i] < 0.0 or cand.sum() <= 1e-8:
                        continue
                    cand /= cand.sum()
                    a1, a2 = _score_weights_fast(mats, true_cols, cand, indices=indices)
                    key = (round(a2, 8), round(a1, 8))
                    if key > best_key:
                        best_key = key
                        best_w = cand
                        improved = True

    return best_w, float(best_key[1]), float(best_key[0])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 3 Cross-Family Candidate Posterior Blender")
    p.add_argument("--mode", choices=["eval", "sub"], required=True)
    p.add_argument("--cands", nargs="+", required=True, help="Candidate JSONL paths")
    p.add_argument("--names", nargs="*", default=None, help="Optional display names matching --cands")
    p.add_argument("--weights", nargs="*", type=float, default=None, help="Explicit ensemble weights")
    p.add_argument("--oof-ref", type=str, default=None, help="OOF parquet with row_id, task_id, query_len, y_true")
    p.add_argument("--optimize-weights", action="store_true", help="Optimize simplex weights in eval mode (+ nested 5-fold check)")
    p.add_argument("--temperature", type=float, default=1.0, help="Candidate distribution temperature before blending")
    p.add_argument("--log-linear", action="store_true", help="Use log-linear (geometric) candidate pooling instead of linear")
    p.add_argument("--sample-sub", type=str, default=str(config.SAMPLE_SUB_PATH))
    p.add_argument("--out-sub", type=str, default=None)
    p.add_argument("--out-oof", type=str, default=None)
    p.add_argument("--out-cands", type=str, default=None)
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    cand_paths = [Path(p) for p in args.cands]
    n_models = len(cand_paths)
    names = args.names if (args.names and len(args.names) == n_models) else [p.stem for p in cand_paths]
    cand_maps = [load_cands_jsonl(p) for p in cand_paths]

    if args.mode == "eval":
        assert args.oof_ref is not None, "--oof-ref is required in eval mode"
        ref_df = pd.read_parquet(args.oof_ref)
        fp_df = pl.read_parquet(config.FINGERPRINTS_PATH) if config.FINGERPRINTS_PATH.exists() else None
        row_ids = ref_df["row_id"].astype(str).tolist()
        task_ids = ref_df["task_id"].astype(str).tolist()
        y_true = ref_df["y_true"].astype(str).tolist()
        query_lens = ref_df["query_len"].to_numpy() if "query_len" in ref_df.columns else None

        print(f"=== Single-Model Standings ({len(row_ids)} queries) ===")
        top1_preds: list[list[str]] = []
        top2_sets: list[list[set[str]]] = []
        oracle_at_2 = np.zeros(len(row_ids), dtype=bool)
        oracle_in_pool = np.zeros(len(row_ids), dtype=bool)

        for name, cmap in zip(names, cand_maps):
            p1, p2 = [], []
            t2_list: list[set[str]] = []
            for idx_r, (rid, yt) in enumerate(zip(row_ids, y_true)):
                c1, c2, _ = blend_row_candidates([cmap.get(rid, {})], [1.0], temperature=args.temperature)
                p1.append(c1)
                p2.append(c2)
                t2_list.append({c1, c2})
                if yt == c1 or yt == c2:
                    oracle_at_2[idx_r] = True
                if yt in cmap.get(rid, {}):
                    oracle_in_pool[idx_r] = True
            top1_preds.append(p1)
            top2_sets.append(t2_list)
            m = compute_detailed_metrics(
                y_true=y_true,
                pred_1=p1,
                pred_2=p2,
                query_lens=query_lens,
                fingerprints_df=fp_df,
                task_ids=task_ids,
            )
            print(f"  {name:35s} | acc1={m['acc1']:.5f} | acc2={m['acc2']:.5f} | gain@2={m['gain_at_2']:.5f}")

        print(f"  Oracle Union (@2 across models): {oracle_at_2.mean():.5f} | In Top-10 Union: {oracle_in_pool.mean():.5f}")

        if n_models > 1:
            print("\n=== Pairwise Top-1 Prediction Agreement ===")
            for i in range(n_models):
                row_s = []
                for j in range(n_models):
                    agr = float(np.mean([a == b for a, b in zip(top1_preds[i], top1_preds[j])]))
                    row_s.append(f"{agr:.3f}")
                print(f"  {names[i]:28s}: " + "  ".join(row_s))

        if args.weights is not None:
            assert len(args.weights) == n_models, "weights length must match cands length"
            raw_w = np.array(args.weights, dtype=np.float64)
            eff_w = raw_w / raw_w.sum()
        elif args.optimize_weights and n_models > 1:
            mats, true_cols = _prebuild_eval_tensors(
                row_ids=row_ids,
                y_true=y_true,
                cand_maps=cand_maps,
                temperature=args.temperature,
                log_linear=args.log_linear,
            )
            eff_w, opt_a1, opt_a2 = optimize_ensemble_weights(
                mats=mats,
                true_cols=true_cols,
                n_models=n_models,
                seed=args.seed,
            )
            print("\n=== Optimized Simplex Weights ===")
            for name, wv in zip(names, eff_w):
                print(f"  {name:35s}: {wv:.4f}")
            print(f"  In-Sample Ensemble Score: acc1={opt_a1:.5f} | acc2={opt_a2:.5f}")

            # Machine-grouped 5-fold Nested CV verification (prevents weight overfitting)
            unique_tids = sorted(set(task_ids))
            if len(unique_tids) >= 5:
                tid_to_group = {t: i % 5 for i, t in enumerate(unique_tids)}
                nested_p1 = [""] * len(row_ids)
                nested_p2 = [""] * len(row_ids)
                nested_folds = np.array([tid_to_group[t] for t in task_ids])
                for nf in range(5):
                    tr_idx = np.where(nested_folds != nf)[0].tolist()
                    va_idx = np.where(nested_folds == nf)[0].tolist()
                    fw, _, _ = optimize_ensemble_weights(
                        mats=mats,
                        true_cols=true_cols,
                        n_models=n_models,
                        indices=tr_idx,
                        seed=args.seed + nf,
                    )
                    for r_i in va_idx:
                        rid = row_ids[r_i]
                        p1, p2, _ = blend_row_candidates(
                            [cm.get(rid, {}) for cm in cand_maps],
                            fw.tolist(),
                            temperature=args.temperature,
                            log_linear=args.log_linear,
                        )
                        nested_p1[r_i] = p1
                        nested_p2[r_i] = p2
                nm = compute_detailed_metrics(
                    y_true=y_true,
                    pred_1=nested_p1,
                    pred_2=nested_p2,
                    query_lens=query_lens,
                    fingerprints_df=fp_df,
                    task_ids=task_ids,
                )
                print(
                    f"  Nested 5-Fold CV Ensemble: acc1={nm['acc1']:.5f} | acc2={nm['acc2']:.5f} | "
                    f"gain@2={nm['gain_at_2']:.5f}"
                )
        else:
            eff_w = np.full(n_models, 1.0 / n_models, dtype=np.float64)

        rows_out, cands_out = [], []
        for idx_r, (tid, rid, yt) in enumerate(zip(task_ids, row_ids, y_true)):
            p1, p2, cands = blend_row_candidates(
                [cm.get(rid, {}) for cm in cand_maps],
                eff_w.tolist(),
                temperature=args.temperature,
                log_linear=args.log_linear,
            )
            rec = {
                "task_id": tid,
                "row_id": rid,
                "y_true": yt,
                "pred_1": p1,
                "pred_2": p2,
            }
            if query_lens is not None:
                rec["query_len"] = int(query_lens[idx_r])
            rows_out.append(rec)
            cands_out.append({"task_id": tid, "row_id": rid, "y_true": yt, "candidates": cands})

        ens_df = pd.DataFrame(rows_out)
        final_metrics = compute_detailed_metrics(
            y_true=ens_df["y_true"].tolist(),
            pred_1=ens_df["pred_1"].tolist(),
            pred_2=ens_df["pred_2"].tolist(),
            query_lens=ens_df["query_len"].to_numpy() if "query_len" in ens_df.columns else None,
            fingerprints_df=fp_df,
            task_ids=ens_df["task_id"].tolist(),
        )
        print("\n=== Final Ensemble Detailed Metrics ===")
        print("Weights:", [round(float(w), 4) for w in eff_w])
        print(json.dumps(final_metrics, indent=2))

        if args.out_oof:
            out_p = Path(args.out_oof)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            ens_df.to_parquet(out_p, index=False)
            print(f"Saved ensemble OOF parquet: {out_p}")
        if args.out_cands:
            out_c = Path(args.out_cands)
            out_c.parent.mkdir(parents=True, exist_ok=True)
            with open(out_c, "w", encoding="utf-8") as f:
                for rec in cands_out:
                    f.write(json.dumps(rec) + "\n")
            print(f"Saved ensemble OOF candidates JSONL: {out_c}")
    else:
        sample_sub = pd.read_csv(args.sample_sub)
        if args.weights is not None:
            assert len(args.weights) == n_models, "weights length must match cands length"
            raw_w = [float(w) for w in args.weights]
        else:
            raw_w = [1.0] * n_models
        w_sum = sum(raw_w)
        norm_w = [w / w_sum for w in raw_w]

        sub_rows: list[dict[str, str]] = []
        cand_rows: list[dict[str, Any]] = []
        for rid in sample_sub["row_id"].astype(str).tolist():
            p1, p2, cands = blend_row_candidates(
                [cm.get(rid, {}) for cm in cand_maps],
                norm_w,
                fallback="ora",
                temperature=args.temperature,
                log_linear=args.log_linear,
            )
            sub_rows.append({"row_id": rid, "pred_1": p1, "pred_2": p2})
            cand_rows.append({"row_id": rid, "candidates": cands})

        sub_df = pd.DataFrame(sub_rows)
        val_diag = validate_submission_task3(sub_df, sample_sub)
        print("Ensemble Submission validation passed:", val_diag)
        print("Normalized Weights:", [round(w, 4) for w in norm_w])

        out_sub = Path(args.out_sub) if args.out_sub else (config.PREDS_DIR / "sub_ensemble.csv")
        out_sub.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_csv(out_sub, index=False)
        print(f"Saved ensemble submission CSV: {out_sub}")

        if args.out_cands:
            out_c = Path(args.out_cands)
            out_c.parent.mkdir(parents=True, exist_ok=True)
            with open(out_c, "w", encoding="utf-8") as f:
                for rec in cand_rows:
                    f.write(json.dumps(rec) + "\n")
            print(f"Saved ensemble test candidates JSONL: {out_c}")


if __name__ == "__main__":
    main()
