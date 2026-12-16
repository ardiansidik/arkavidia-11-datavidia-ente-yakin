"""Phase 0 Forensic EDA & Adversarial Shift Audit for Task 3 (Cipher Machines)."""

from __future__ import annotations

import gc
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.seeding import seed_everything
from shared.utils import timer
from task_3.src import config

VOWELS = set(config.VOWELS)
RARE_OUT_CHARS = set("cfjqvxz")

OOD_PAL_TEST_TASKS = [
    "T10081",
    "T35135",
    "T35416",
    "T56450",
    "T81433",
    "T86928",
    "T97250",
]


def compute_fingerprints(df: pl.DataFrame, split_name: str, tr_overlap_set: set[str]) -> pl.DataFrame:
    """Compute per-task structural fingerprints on a standardized 6-support basis."""
    grouped: dict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)
    for tid, inp, out in zip(
        df["task_id"].to_list(),
        df["input"].to_list(),
        df["output"].to_list(),
    ):
        grouped[tid].append((inp.split(" "), out.split(" ")))

    records: list[dict] = []
    for tid, pairs in grouped.items():
        nw = 0
        eq_l = 0
        exact_id = 0
        pal = 0
        two_lm1 = 0
        two_l = 0
        rev_exact = 0
        vow_same = 0.0
        cons_same = 0.0
        ldiffs: list[int] = []
        in_chars = 0
        out_chars = 0
        rare_out = 0
        out_vowel = 0
        out_char_set: set[str] = set()
        word_outs: dict[str, set[str]] = defaultdict(set)

        for iws, ows in pairs:
            for iw, ow in zip(iws, ows):
                nw += 1
                li, lo = len(iw), len(ow)
                in_chars += li
                out_chars += lo
                ldiffs.append(lo - li)
                if lo == li:
                    eq_l += 1
                    if iw == ow:
                        exact_id += 1
                    if ow == iw[::-1]:
                        rev_exact += 1
                    vt = sum(1 for c in iw if c in VOWELS)
                    ct = li - vt
                    if vt:
                        vow_same += sum(1 for a, b in zip(iw, ow) if a in VOWELS and a == b) / vt
                    if ct:
                        cons_same += sum(1 for a, b in zip(iw, ow) if a not in VOWELS and a == b) / ct
                if lo == 2 * li - 1:
                    two_lm1 += 1
                if lo == 2 * li:
                    two_l += 1
                if lo >= 5 and ow == ow[::-1]:
                    pal += 1
                for c in ow:
                    out_char_set.add(c)
                    if c in RARE_OUT_CHARS:
                        rare_out += 1
                    if c in VOWELS:
                        out_vowel += 1
                word_outs[iw].add(ow)

        ld_arr = np.asarray(ldiffs, dtype=np.float32)
        records.append(
            {
                "task_id": tid,
                "split": split_name,
                "in_test_tr": bool(tid in tr_overlap_set),
                "nw": int(nw),
                "frac_eq_len": float(eq_l / nw),
                "frac_id": float(exact_id / nw),
                "frac_pal": float(pal / nw),
                "frac_2lm1": float(two_lm1 / nw),
                "frac_2l": float(two_l / nw),
                "frac_rev": float(rev_exact / nw),
                "eq_vow_same": float(vow_same / max(1, eq_l)),
                "eq_cons_same": float(cons_same / max(1, eq_l)),
                "mean_ldiff": float(ld_arr.mean()),
                "std_ldiff": float(ld_arr.std()),
                "min_ldiff": int(ld_arr.min()),
                "max_ldiff": int(ld_arr.max()),
                "frac_rare_out": float(rare_out / max(1, out_chars)),
                "out_vowel_ratio": float(out_vowel / max(1, out_chars)),
                "n_unique_out_chars": int(len(out_char_set)),
                "max_word_variants": int(max(len(v) for v in word_outs.values())),
                "in_chars": int(in_chars),
                "out_chars": int(out_chars),
            }
        )

    return pl.DataFrame(records)


def run_determinism_and_state_audit(
    train: pl.DataFrame,
    test: pl.DataFrame,
    n_train_pos0: int = 5000,
    n_train_cond: int = 1000,
) -> dict:
    """Measure pos-0 determinism, adjacent repetition invariance, and state trigger rates."""
    rng = np.random.default_rng(config.SEED)
    all_tr_tids = train["task_id"].unique(maintain_order=True).to_list()
    samp_tids = rng.choice(all_tr_tids, size=n_train_pos0, replace=False).tolist()
    tr_sub = train.filter(pl.col("task_id").is_in(samp_tids))

    def pos0_and_adj_stats(df_sub: pl.DataFrame) -> dict:
        pos0_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        adj_same = 0
        adj_tot = 0
        max_vars: Counter[int] = Counter()
        task_word_outs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

        for tid, inp, out in zip(
            df_sub["task_id"].to_list(),
            df_sub["input"].to_list(),
            df_sub["output"].to_list(),
        ):
            iws = inp.split(" ")
            ows = out.split(" ")
            pos0_groups[(tid, iws[0])].append(ows[0])
            for j, (iw, ow) in enumerate(zip(iws, ows)):
                task_word_outs[tid][iw].add(ow)
                if j > 0 and iws[j - 1] == iw:
                    adj_tot += 1
                    if ows[j - 1] == ow:
                        adj_same += 1

        pos0_rep_groups = 0
        pos0_exact_groups = 0
        for outs in pos0_groups.values():
            if len(outs) > 1:
                pos0_rep_groups += 1
                if len(set(outs)) == 1:
                    pos0_exact_groups += 1

        stateless_tasks = 0
        for wmap in task_word_outs.values():
            mv = max(len(v) for v in wmap.values())
            max_vars[min(mv, 10)] += 1
            if mv == 1:
                stateless_tasks += 1

        return {
            "n_tasks": len(task_word_outs),
            "pos0_repeated_word_groups": pos0_rep_groups,
            "pos0_identical_groups": pos0_exact_groups,
            "pos0_determinism_rate": float(pos0_exact_groups / max(1, pos0_rep_groups)),
            "adjacent_ww_same": adj_same,
            "adjacent_ww_total": adj_tot,
            "adjacent_ww_agreement": float(adj_same / max(1, adj_tot)),
            "stateless_tasks": stateless_tasks,
            "max_word_variants_dist": {str(k): int(v) for k, v in sorted(max_vars.items())},
        }

    tr_det = pos0_and_adj_stats(tr_sub)
    te_sup = test.filter(pl.col("role") == "support")
    te_det = pos0_and_adj_stats(te_sup)

    # Conditioned agreement rates on 1,000 train tasks
    cond_tids = set(samp_tids[:n_train_cond])
    tr_cond_df = tr_sub.filter(pl.col("task_id").is_in(list(cond_tids)))
    by_task: dict[str, list[tuple[list[str], list[str]]]] = defaultdict(list)
    for tid, inp, out in zip(
        tr_cond_df["task_id"].to_list(),
        tr_cond_df["input"].to_list(),
        tr_cond_df["output"].to_list(),
    ):
        by_task[tid].append((inp.split(" "), out.split(" ")))

    cond_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cond_keys = [
        "uncond",
        "prev_word",
        "w_idx",
        "w_idx_mod2",
        "w_idx_mod3",
        "w_idx_mod4",
        "prev_first_char",
        "prev_last_char",
        "prev_last_is_vow",
        "prev_len",
        "c_pos_mod2",
        "c_pos_mod3",
        "c_pos_mod4",
        "n_let_mod2",
        "n_let_mod3",
        "n_let_mod4",
        "n_vow_mod2",
        "n_vow_mod3",
        "n_vow_mod4",
        "n_cons_mod2",
        "n_cons_mod3",
        "n_cons_mod4",
    ]
    for tid, sentences in by_task.items():
        occ_by_word: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        for iws, ows in sentences:
            c_pos = 0
            n_vow = 0
            n_let = 0
            for j, (iw, ow) in enumerate(zip(iws, ows)):
                prev = iws[j - 1] if j > 0 else "^"
                feats = {
                    "uncond": 0,
                    "prev_word": prev,
                    "w_idx": j,
                    "w_idx_mod2": j % 2,
                    "w_idx_mod3": j % 3,
                    "w_idx_mod4": j % 4,
                    "prev_first_char": prev[0],
                    "prev_last_char": prev[-1],
                    "prev_last_is_vow": "^" if j == 0 else ("V" if prev[-1] in VOWELS else "C"),
                    "prev_len": 0 if j == 0 else len(prev),
                    "c_pos_mod2": c_pos % 2,
                    "c_pos_mod3": c_pos % 3,
                    "c_pos_mod4": c_pos % 4,
                    "n_let_mod2": n_let % 2,
                    "n_let_mod3": n_let % 3,
                    "n_let_mod4": n_let % 4,
                    "n_vow_mod2": n_vow % 2,
                    "n_vow_mod3": n_vow % 3,
                    "n_vow_mod4": n_vow % 4,
                    "n_cons_mod2": (n_let - n_vow) % 2,
                    "n_cons_mod3": (n_let - n_vow) % 3,
                    "n_cons_mod4": (n_let - n_vow) % 4,
                }
                occ_by_word[iw].append((ow, feats))
                c_pos += len(iw) + 1
                n_let += len(iw)
                n_vow += sum(1 for c in iw if c in VOWELS)

        for k in cond_keys:
            agree = 0
            total = 0
            for lst in occ_by_word.values():
                if len(lst) < 2:
                    continue
                by_val: dict = defaultdict(list)
                for ow, f in lst:
                    by_val[f[k]].append(ow)
                for outs in by_val.values():
                    m = len(outs)
                    if m < 2:
                        continue
                    c = Counter(outs)
                    total += m * (m - 1) // 2
                    agree += sum(v * (v - 1) // 2 for v in c.values())
            cond_stats[k][0] += agree
            cond_stats[k][1] += total

    cond_rates = {
        k: {
            "agree": int(a),
            "total": int(t),
            "rate": round(float(a / max(1, t)), 5),
        }
        for k, (a, t) in sorted(cond_stats.items(), key=lambda x: -x[1][0] / max(1, x[1][1]))
    }

    return {
        "train_sample": tr_det,
        "test_support_all": te_det,
        "conditioned_agreement_1000_train_tasks": cond_rates,
    }


def run_collision_audit(train: pl.DataFrame, test: pl.DataFrame) -> dict:
    """Check cross-task machine uniqueness via position-0 deterministic mappings."""
    tr_pos0: dict[str, dict[str, str]] = defaultdict(dict)
    for tid, inp, out in zip(train["task_id"].to_list(), train["input"].to_list(), train["output"].to_list()):
        iw0 = inp.split(" ", 1)[0]
        ow0 = out.split(" ", 1)[0]
        tr_pos0[tid][iw0] = ow0

    te_sup = test.filter(pl.col("role") == "support")
    te_pos0: dict[str, dict[str, str]] = defaultdict(dict)
    for tid, inp, out in zip(te_sup["task_id"].to_list(), te_sup["input"].to_list(), te_sup["output"].to_list()):
        iw0 = inp.split(" ", 1)[0]
        ow0 = out.split(" ", 1)[0]
        te_pos0[tid][iw0] = ow0

    # Build inverted index over train pos0 (word, out) mappings
    inv_all: dict[tuple[str, str], list[str]] = defaultdict(list)
    for tid, wmap in tr_pos0.items():
        for w, ow in wmap.items():
            inv_all[(w, ow)].append(tid)

    # 1. Test T vs Train collisions
    te_tr_ge2 = 0
    te_tr_ge3 = 0
    te_tr_full_matches: list[dict] = []
    for te_tid, wmap in te_pos0.items():
        cand_counts: Counter[str] = Counter()
        for w, ow in wmap.items():
            for tr_tid in inv_all.get((w, ow), []):
                cand_counts[tr_tid] += 1
        for tr_tid, cnt in cand_counts.items():
            if cnt >= 2:
                te_tr_ge2 += 1
            if cnt >= 3:
                te_tr_ge3 += 1
                shared_words = set(wmap) & set(tr_pos0[tr_tid])
                all_agree = all(wmap[w] == tr_pos0[tr_tid][w] for w in shared_words)
                if all_agree:
                    te_tr_full_matches.append(
                        {
                            "test_tid": te_tid,
                            "train_tid": tr_tid,
                            "n_shared_pos0": len(shared_words),
                            "n_matched": cnt,
                        }
                    )

    # 2. Within-train collisions (skip overly broad identity buckets > 400 to isolate real machine matches,
    #    and separately verify exact collisions on common anchor triple ('ora', 'nobelatde', 'nipu'))
    anchor_triples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for tid, wmap in tr_pos0.items():
        if "ora" in wmap and "nobelatde" in wmap and "nipu" in wmap:
            anchor_triples[(wmap["ora"], wmap["nobelatde"], wmap["nipu"])].append(tid)
    shared_anchor_triples = {k: v for k, v in anchor_triples.items() if len(v) > 1}

    tr_tr_ge3_nonid = 0
    tr_tr_full_matches: list[dict] = []
    tr_tids_list = list(tr_pos0.keys())
    inv_nonid: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, tid in enumerate(tr_tids_list):
        for w, ow in tr_pos0[tid].items():
            if w != ow:
                inv_nonid[(w, ow)].append(idx)

    for idx, tid in enumerate(tr_tids_list):
        cand_counts_idx: Counter[int] = Counter()
        wmap = tr_pos0[tid]
        for w, ow in wmap.items():
            if w == ow:
                continue
            bucket = inv_nonid.get((w, ow), [])
            if len(bucket) > 400:
                continue
            for j in bucket:
                if j > idx:
                    cand_counts_idx[j] += 1
        for j, cnt in cand_counts_idx.items():
            if cnt >= 3:
                tr_tr_ge3_nonid += 1
                other_tid = tr_tids_list[j]
                shared_words = set(wmap) & set(tr_pos0[other_tid])
                if len(shared_words) >= 3 and all(wmap[w] == tr_pos0[other_tid][w] for w in shared_words):
                    tr_tr_full_matches.append(
                        {
                            "tid_a": tid,
                            "tid_b": other_tid,
                            "n_shared_pos0": len(shared_words),
                            "n_matched_nonid": cnt,
                        }
                    )

    max_bucket = max((len(v) for v in inv_all.values()), default=0)
    top_buckets = [
        {"pair": f"{k[0]}->{k[1]}", "count": len(v)}
        for k, v in sorted(inv_all.items(), key=lambda x: -len(x[1]))[:10]
    ]

    return {
        "train_tasks_checked": len(tr_pos0),
        "test_T_tasks_checked": len(te_pos0),
        "max_pos0_mapping_bucket_in_train": max_bucket,
        "top_10_pos0_mapping_buckets": top_buckets,
        "test_T_vs_train_pairs_ge2_shared_pos0": te_tr_ge2,
        "test_T_vs_train_pairs_ge3_shared_pos0": te_tr_ge3,
        "test_T_vs_train_full_shared_pos0_agreement_ge3": te_tr_full_matches[:20],
        "test_T_vs_train_full_shared_pos0_agreement_count": len(te_tr_full_matches),
        "train_tasks_with_ora_nobelatde_nipu_at_pos0": sum(len(v) for v in anchor_triples.values()),
        "train_shared_ora_nobelatde_nipu_triple_groups": len(shared_anchor_triples),
        "within_train_pairs_ge3_nonid_pos0": tr_tr_ge3_nonid,
        "within_train_full_shared_pos0_agreement_ge3_count": len(tr_tr_full_matches),
        "within_train_full_shared_pos0_agreement_samples": tr_tr_full_matches[:20],
    }


def export_raw_audit_samples(train: pl.DataFrame, test: pl.DataFrame, adv_top_tids: list[str]) -> None:
    """Write human-readable raw samples and state traces to task_3/artifacts/audit/."""
    # 1. Diverse train tasks
    diverse_train_tids = [
        "TR00000",
        "TR00001",
        "TR00002",
        "TR00003",
        "TR00004",
        "TR00005",
        "TR04965",
        "TR10000",
        "TR15000",
        "TR19615",
        "TR20000",
        "TR25000",
        "TR27632",
        "TR30000",
        "TR30599",
    ]
    tr_lines: list[str] = ["=== TASK 3 RAW AUDIT SAMPLES: TRAIN (15 DIVERSE MACHINES) ===\n"]
    for tid in diverse_train_tids:
        rows = train.filter(pl.col("task_id") == tid).sort("row_id")
        tr_lines.append(f"\n--- {tid} (showing support rows 00..05 + query rows 08..12) ---")
        for rid, inp, out in zip(rows["row_id"].to_list(), rows["input"].to_list(), rows["output"].to_list()):
            idx = int(rid.split("_")[1])
            if idx <= 5 or idx >= 8:
                tag = "SUP" if idx <= 5 else "QRY"
                pairs = " | ".join(f"{a}->{b}" for a, b in zip(inp.split(" "), out.split(" ")))
                tr_lines.append(f"  [{tag} {rid}] {pairs}")
    (config.AUDIT_DIR / "raw_samples_train.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")

    # 2. Test regular, Test OOD palindrome/mirror, and Test TR
    regular_te = [t for t in ["T10164", "T10167", "T10175", "T10412", "T10466", "T25300", "T40266", "T38313"] if t not in OOD_PAL_TEST_TASKS]
    tr_te_sample = sorted(test.filter(pl.col("task_id").str.starts_with("TR"))["task_id"].unique().to_list())[:4]

    te_lines: list[str] = ["=== TASK 3 RAW AUDIT SAMPLES: TEST REGULAR, OOD PALINDROME & TEST_TR ===\n"]
    te_lines.append("\n[SECTION A] REGULAR TEST_T TASKS (8 tasks)")
    for tid in regular_te:
        sub = test.filter(pl.col("task_id") == tid)
        te_lines.append(f"\n--- {tid} ---")
        for rid, role, inp, out in zip(
            sub["row_id"].to_list(), sub["role"].to_list(), sub["input"].to_list(), sub["output"].to_list()
        ):
            if role == "support":
                pairs = " | ".join(f"{a}->{b}" for a, b in zip(inp.split(" "), out.split(" ")))
                te_lines.append(f"  [SUP {rid}] {pairs}")
            else:
                te_lines.append(f"  [QRY {rid}] {inp}  ==> target_word={inp.split(' ')[-1]}")

    te_lines.append("\n\n[SECTION B] OOD PALINDROME / 2L-1 TEST_T TASKS (7 tasks)")
    for tid in OOD_PAL_TEST_TASKS:
        sub = test.filter(pl.col("task_id") == tid)
        te_lines.append(f"\n--- {tid} (OOD PALINDROME/MIRROR) ---")
        for rid, role, inp, out in zip(
            sub["row_id"].to_list(), sub["role"].to_list(), sub["input"].to_list(), sub["output"].to_list()
        ):
            if role == "support":
                pairs = " | ".join(f"{a}->{b}" for a, b in zip(inp.split(" "), out.split(" ")))
                te_lines.append(f"  [SUP {rid}] {pairs}")
            else:
                te_lines.append(f"  [QRY {rid}] {inp}  ==> target_word={inp.split(' ')[-1]}")

    te_lines.append("\n\n[SECTION C] TEST_TR TASKS (4 machines overlapping train.csv)")
    for tid in tr_te_sample:
        tr_rows = train.filter(pl.col("task_id") == tid).sort("row_id").head(4)
        te_rows = test.filter(pl.col("task_id") == tid)
        te_lines.append(f"\n--- {tid} ---")
        for rid, inp, out in zip(tr_rows["row_id"].to_list(), tr_rows["input"].to_list(), tr_rows["output"].to_list()):
            pairs = " | ".join(f"{a}->{b}" for a, b in zip(inp.split(" "), out.split(" ")))
            te_lines.append(f"  [TRN {rid}] {pairs}")
        for rid, inp in zip(te_rows["row_id"].to_list(), te_rows["input"].to_list()):
            te_lines.append(f"  [QRY {rid}] {inp}  ==> target_word={inp.split(' ')[-1]}")

    te_lines.append(f"\n\n[SECTION D] TOP ADVERSARIAL TEST TASKS: {', '.join(adv_top_tids)}")
    (config.AUDIT_DIR / "raw_samples_test_and_ood.txt").write_text("\n".join(te_lines) + "\n", encoding="utf-8")

    # 3. State transition trace on TR00000, TR00004, TR30000, T10164
    trace_lines: list[str] = ["=== STATE TRANSITION TRACE (REPEATED WORDS) ===\n"]
    for tid, is_train, focus_words in [
        ("TR00000", True, {"ora", "nobelatde", "nipu", "nudam"}),
        ("TR00004", True, {"ora", "gegamosmi", "nogi", "dogeyu", "supame"}),
        ("TR30000", True, {"supame", "nobelatde", "teklore", "lasidi", "dogeyu"}),
        ("T10164", False, {"ora", "nobelatde", "gurumde", "nipu", "nowegami"}),
    ]:
        df_t = train.filter(pl.col("task_id") == tid) if is_train else test.filter((pl.col("task_id") == tid) & (pl.col("role") == "support"))
        trace_lines.append(f"\n--- {tid} ---")
        for rid, inp, out in zip(df_t["row_id"].to_list(), df_t["input"].to_list(), df_t["output"].to_list()):
            iws = inp.split(" ")
            ows = out.split(" ")
            c_pos = 0
            n_let = 0
            n_vow = 0
            for j, (iw, ow) in enumerate(zip(iws, ows)):
                if iw in focus_words:
                    trace_lines.append(
                        f"  {rid} w_idx={j} c_pos={c_pos:2d} let={n_let:2d} vow={n_vow:2d} "
                        f"prev={iws[j-1] if j>0 else '^':10s} | {iw:10s} -> {ow:14s}"
                    )
                c_pos += len(iw) + 1
                n_let += len(iw)
                n_vow += sum(1 for c in iw if c in VOWELS)
    (config.AUDIT_DIR / "state_transition_audit.txt").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")


def main() -> None:
    seed_everything(config.SEED)
    print(f"[Task 3 Phase 0] Running Forensic EDA with SEED={config.SEED}")

    with timer("Load raw CSVs"):
        train = pl.read_csv(config.TRAIN_PATH)
        test = pl.read_csv(config.TEST_PATH)
        sub = pl.read_csv(config.SAMPLE_SUB_PATH)

    # 1. Schema, nulls, duplicates, alignment
    with timer("1. Integrity & Schema Audit"):
        tr_tasks = set(train["task_id"].unique().to_list())
        te_t_df = test.filter(pl.col("task_id").str.starts_with("T") & ~pl.col("task_id").str.starts_with("TR"))
        te_tr_df = test.filter(pl.col("task_id").str.starts_with("TR"))
        te_q_df = test.filter(pl.col("role") == "query")
        te_s_df = test.filter(pl.col("role") == "support")

        te_t_tasks = set(te_t_df["task_id"].unique().to_list())
        te_tr_tasks = set(te_tr_df["task_id"].unique().to_list())

        last_words_q = [s.split(" ")[-1] for s in te_q_df["input"].to_list()]
        in_chars_tr = "".join(sorted(set("".join(train["input"].to_list()))))
        out_chars_tr = "".join(sorted(set("".join(train["output"].to_list()))))
        in_chars_te = "".join(sorted(set("".join(test["input"].to_list()))))
        out_chars_te = "".join(sorted(set("".join(te_s_df["output"].to_list()))))

        tr_in_wc = train["input"].str.split(" ").list.len()
        tr_out_wc = train["output"].str.split(" ").list.len()
        te_s_in_wc = te_s_df["input"].str.split(" ").list.len()
        te_s_out_wc = te_s_df["output"].str.split(" ").list.len()

        tr_vocab = set(w for s in train["input"].to_list() for w in s.split(" "))
        te_sup_vocab = set(w for s in te_s_df["input"].to_list() for w in s.split(" "))
        te_q_vocab = set(w for s in te_q_df["input"].to_list() for w in s.split(" "))

        integrity = {
            "train_shape": list(train.shape),
            "test_shape": list(test.shape),
            "sample_sub_shape": list(sub.shape),
            "train_nulls": {k: int(v[0]) for k, v in train.null_count().to_dict(as_series=False).items()},
            "test_nulls": {k: int(v[0]) for k, v in test.null_count().to_dict(as_series=False).items()},
            "sub_nulls": {k: int(v[0]) for k, v in sub.null_count().to_dict(as_series=False).items()},
            "train_unique_tasks": len(tr_tasks),
            "test_T_unique_tasks": len(te_t_tasks),
            "test_TR_unique_tasks": len(te_tr_tasks),
            "train_test_T_overlap": len(tr_tasks & te_t_tasks),
            "train_test_TR_overlap": len(tr_tasks & te_tr_tasks),
            "test_query_rowid_exact_match_sub": bool(te_q_df["row_id"].to_list() == sub["row_id"].to_list()),
            "sample_sub_copies_last_word": bool(last_words_q == sub["pred_1"].to_list()),
            "sample_sub_pred1_eq_pred2": bool(sub["pred_1"].to_list() == sub["pred_2"].to_list()),
            "train_word_count_mismatches": int((tr_in_wc != tr_out_wc).sum()),
            "test_support_word_count_mismatches": int((te_s_in_wc != te_s_out_wc).sum()),
            "train_input_chars": in_chars_tr,
            "test_input_chars": in_chars_te,
            "train_output_chars": out_chars_tr,
            "test_support_output_chars": out_chars_te,
            "train_unique_words": len(tr_vocab),
            "test_support_unique_words": len(te_sup_vocab),
            "test_query_unique_words": len(te_q_vocab),
            "test_oov_words_vs_train": len((te_sup_vocab | te_q_vocab) - tr_vocab),
        }
        print("Integrity check:", json.dumps(integrity, indent=2))

    # 2. Full Support/Query Mirror Audit across ALL 30,600 train tasks
    with timer("2. Full 30,600-Task Support/Query Mirror Audit"):
        tr_idx_df = train.with_columns(
            [
                pl.col("row_id").str.slice(-2, 2).cast(pl.Int32).alias("idx"),
                pl.col("input").str.split(" ").list.len().alias("nw"),
            ]
        )
        idx_stats_df = (
            tr_idx_df.group_by("idx")
            .agg(
                [
                    pl.col("nw").min().alias("min_w"),
                    pl.col("nw").mean().round(3).alias("mean_w"),
                    pl.col("nw").max().alias("max_w"),
                    (pl.col("nw") == 1).mean().round(4).alias("frac_len1"),
                ]
            )
            .sort("idx")
        )

        sup_00_07: dict[str, set[str]] = defaultdict(set)
        sup_00_05: dict[str, set[str]] = defaultdict(set)
        q_rows_08_12: list[tuple[str, list[str]]] = []
        for tid, idx, inp in zip(
            tr_idx_df["task_id"].to_list(),
            tr_idx_df["idx"].to_list(),
            tr_idx_df["input"].to_list(),
        ):
            ws = inp.split(" ")
            if idx <= 5:
                sup_00_05[tid].update(ws)
            if idx <= 7:
                sup_00_07[tid].update(ws)
            else:
                q_rows_08_12.append((tid, ws))

        in_00_07 = sum(1 for tid, ws in q_rows_08_12 if ws[-1] in sup_00_07[tid])
        in_00_05 = sum(1 for tid, ws in q_rows_08_12 if ws[-1] in sup_00_05[tid])
        in_self_prefix_tr = sum(1 for _, ws in q_rows_08_12 if ws[-1] in ws[:-1])

        # Test unseen check
        te_sup_words: dict[str, set[str]] = defaultdict(set)
        for tid, inp in zip(te_s_df["task_id"].to_list(), te_s_df["input"].to_list()):
            te_sup_words[tid].update(inp.split(" "))
        tr_all_words_for_overlap: dict[str, set[str]] = defaultdict(set)
        tr_ov_df = train.filter(pl.col("task_id").is_in(list(te_tr_tasks)))
        for tid, inp in zip(tr_ov_df["task_id"].to_list(), tr_ov_df["input"].to_list()):
            tr_all_words_for_overlap[tid].update(inp.split(" "))

        te_t_q = te_q_df.filter(pl.col("task_id").str.starts_with("T") & ~pl.col("task_id").str.starts_with("TR"))
        te_tr_q = te_q_df.filter(pl.col("task_id").str.starts_with("TR"))

        t_in_sup = sum(
            1 for tid, inp in zip(te_t_q["task_id"].to_list(), te_t_q["input"].to_list())
            if inp.split(" ")[-1] in te_sup_words[tid]
        )
        t_in_self = sum(
            1 for inp in te_t_q["input"].to_list() if inp.split(" ")[-1] in inp.split(" ")[:-1]
        )
        tr_in_tr = sum(
            1 for tid, inp in zip(te_tr_q["task_id"].to_list(), te_tr_q["input"].to_list())
            if inp.split(" ")[-1] in tr_all_words_for_overlap[tid]
        )
        tr_in_self = sum(
            1 for inp in te_tr_q["input"].to_list() if inp.split(" ")[-1] in inp.split(" ")[:-1]
        )

        mirror_audit = {
            "train_row_idx_word_counts": idx_stats_df.to_dicts(),
            "train_08_12_total_queries": len(q_rows_08_12),
            "train_08_12_last_word_in_00_07": in_00_07,
            "train_08_12_last_word_in_00_05": in_00_05,
            "train_08_12_last_word_in_self_prefix": in_self_prefix_tr,
            "train_08_12_last_word_in_self_prefix_rate": round(in_self_prefix_tr / len(q_rows_08_12), 5),
            "test_T_queries": len(te_t_q),
            "test_T_last_word_in_support": t_in_sup,
            "test_T_last_word_in_self_prefix": t_in_self,
            "test_T_last_word_in_self_prefix_rate": round(t_in_self / len(te_t_q), 5),
            "test_TR_queries": len(te_tr_q),
            "test_TR_last_word_in_train_13_rows": tr_in_tr,
            "test_TR_last_word_in_self_prefix": tr_in_self,
            "test_TR_last_word_in_self_prefix_rate": round(tr_in_self / len(te_tr_q), 5),
        }
        del tr_idx_df, q_rows_08_12
        gc.collect()

    # 3. Determinism, Statefulness & Collision Audit
    with timer("3. Determinism & Statefulness Audit"):
        det_state = run_determinism_and_state_audit(train, test)

    with timer("4. Cross-Task Machine Collision Audit"):
        collisions = run_collision_audit(train, test)

    # 4. Full Fingerprinting (30,600 train + 850 test T) & Adversarial Validation
    with timer("5. Task Fingerprinting & Adversarial Validation"):
        tr_00_05 = train.filter(pl.col("row_id").str.slice(-2, 2).is_in(["00", "01", "02", "03", "04", "05"]))
        fp_tr = compute_fingerprints(tr_00_05, "train", te_tr_tasks)
        fp_te = compute_fingerprints(te_s_df, "test_T", te_tr_tasks)
        fp_all = pl.concat([fp_tr, fp_te], how="vertical")
        fp_all.write_parquet(config.FINGERPRINTS_PATH)

        feat_cols = [
            "nw",
            "frac_eq_len",
            "frac_id",
            "frac_pal",
            "frac_2lm1",
            "frac_2l",
            "frac_rev",
            "eq_vow_same",
            "eq_cons_same",
            "mean_ldiff",
            "std_ldiff",
            "min_ldiff",
            "max_ldiff",
            "frac_rare_out",
            "out_vowel_ratio",
            "n_unique_out_chars",
            "max_word_variants",
            "in_chars",
            "out_chars",
        ]
        X_tr = fp_tr.select(feat_cols).to_numpy().astype(np.float32)
        X_te = fp_te.select(feat_cols).to_numpy().astype(np.float32)
        X_tr_ov = fp_tr.filter(pl.col("in_test_tr")).select(feat_cols).to_numpy().astype(np.float32)

        ks_table: list[dict] = []
        for idx, c in enumerate(feat_cols):
            ks_stat = stats.ks_2samp(X_tr[:, idx], X_te[:, idx])
            ks_table.append(
                {
                    "feature": c,
                    "train_mean": round(float(X_tr[:, idx].mean()), 5),
                    "test_T_mean": round(float(X_te[:, idx].mean()), 5),
                    "test_TR_mean": round(float(X_tr_ov[:, idx].mean()), 5),
                    "ks_stat": round(float(ks_stat.statistic), 5),
                    "ks_pvalue": float(ks_stat.pvalue),
                }
            )

        X_adv = np.vstack([X_tr, X_te])
        y_adv = np.array([0] * len(X_tr) + [1] * len(X_te), dtype=np.int32)
        skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
        oof_adv = np.zeros(len(y_adv), dtype=np.float64)
        imps = np.zeros(len(feat_cols), dtype=np.float64)
        for tr_i, va_i in skf.split(X_adv, y_adv):
            clf = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=50,
                random_state=config.SEED,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(X_adv[tr_i], y_adv[tr_i])
            oof_adv[va_i] = clf.predict_proba(X_adv[va_i])[:, 1]
            imps += clf.feature_importances_ / config.N_FOLDS

        adv_auc = float(roc_auc_score(y_adv, oof_adv))
        te_scores = oof_adv[len(X_tr) :]
        te_tids_fp = fp_te["task_id"].to_list()
        top_idx = np.argsort(-te_scores)[:15]
        top_adv_tasks = [
            {
                "task_id": te_tids_fp[i],
                "adv_prob": round(float(te_scores[i]), 4),
                "frac_pal": round(float(X_te[i, feat_cols.index("frac_pal")]), 3),
                "frac_2lm1": round(float(X_te[i, feat_cols.index("frac_2lm1")]), 3),
                "frac_eq_len": round(float(X_te[i, feat_cols.index("frac_eq_len")]), 3),
                "mean_ldiff": round(float(X_te[i, feat_cols.index("mean_ldiff")]), 3),
            }
            for i in top_idx
        ]

        # OOD threshold counts across full 30,600 train vs 850 test_T
        pal_idx = feat_cols.index("frac_pal")
        lm1_idx = feat_cols.index("frac_2lm1")
        shift_audit = {
            "adversarial_auc_full_30600_vs_850": round(adv_auc, 5),
            "top_feature_importances": [
                {"feature": c, "importance": round(float(imp), 2)}
                for c, imp in sorted(zip(feat_cols, imps), key=lambda x: -x[1])[:10]
            ],
            "ood_counts": {
                "train_frac_pal_gt_0.2": int((X_tr[:, pal_idx] > 0.2).sum()),
                "test_T_frac_pal_gt_0.2": int((X_te[:, pal_idx] > 0.2).sum()),
                "train_frac_2lm1_gt_0.3": int((X_tr[:, lm1_idx] > 0.3).sum()),
                "train_frac_2lm1_gt_0.5": int((X_tr[:, lm1_idx] > 0.5).sum()),
                "test_T_frac_2lm1_gt_0.3": int((X_te[:, lm1_idx] > 0.3).sum()),
                "test_T_frac_2lm1_gt_0.5": int((X_te[:, lm1_idx] > 0.5).sum()),
            },
            "top_15_shifted_test_T": top_adv_tasks,
            "ks_comparison": ks_table,
        }
        del tr_00_05, fp_tr, fp_te, fp_all
        gc.collect()

    # 5. Sequence Length Characterization (Context Windows)
    with timer("6. Context Window & Word Length Audit"):
        tr_6sup_chars = (
            train.filter(pl.col("row_id").str.slice(-2, 2).is_in(["00", "01", "02", "03", "04", "05"]))
            .group_by("task_id")
            .agg((pl.col("input").str.len_chars().sum() + pl.col("output").str.len_chars().sum()).alias("c"))["c"]
            .to_numpy()
        )
        tr_13row_chars = (
            train.group_by("task_id")
            .agg((pl.col("input").str.len_chars().sum() + pl.col("output").str.len_chars().sum()).alias("c"))["c"]
            .to_numpy()
        )
        te_6sup_chars = (
            te_s_df.group_by("task_id")
            .agg((pl.col("input").str.len_chars().sum() + pl.col("output").str.len_chars().sum()).alias("c"))["c"]
            .to_numpy()
        )
        te_q_chars = te_q_df["input"].str.len_chars().to_numpy()
        tr_q_chars = (
            train.filter(pl.col("row_id").str.slice(-2, 2).is_in(["08", "09", "10", "11", "12"]))["input"]
            .str.len_chars()
            .to_numpy()
        )
        in_wl = np.array([len(w) for s in train["input"].to_list() for w in s.split(" ")], dtype=np.int32)
        out_wl_tr = np.array([len(w) for s in train["output"].to_list() for w in s.split(" ")], dtype=np.int32)
        out_wl_te = np.array([len(w) for s in te_s_df["output"].to_list() for w in s.split(" ")], dtype=np.int32)

        def qstats(arr: np.ndarray) -> dict:
            return {
                "min": int(arr.min()),
                "median": int(np.median(arr)),
                "p95": int(np.percentile(arr, 95)),
                "p99": int(np.percentile(arr, 99)),
                "max": int(arr.max()),
            }

        seq_lengths = {
            "train_6sup_chars_in_plus_out": qstats(tr_6sup_chars),
            "test_T_6sup_chars_in_plus_out": qstats(te_6sup_chars),
            "train_13row_chars_in_plus_out": qstats(tr_13row_chars),
            "train_08_12_query_chars": qstats(tr_q_chars),
            "test_query_chars": qstats(te_q_chars),
            "input_word_chars": qstats(in_wl),
            "train_output_word_chars": qstats(out_wl_tr),
            "test_support_output_word_chars": qstats(out_wl_te),
        }

    # 6. Export raw samples & full JSON summary
    with timer("7. Export Audit Reports & Raw Samples"):
        export_raw_audit_samples(train, test, [t["task_id"] for t in top_adv_tasks[:10]])
        summary = {
            "integrity": integrity,
            "mirror_audit": mirror_audit,
            "determinism_and_state": det_state,
            "collisions": collisions,
            "shift_and_adversarial": shift_audit,
            "sequence_lengths": seq_lengths,
        }
        config.EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== KEY FORENSIC SUMMARY ===")
    print("Adversarial ROC-AUC (30,600 train vs 850 test_T):", shift_audit["adversarial_auc_full_30600_vs_850"])
    print("OOD palindrome (>0.2) counts (train vs test_T):", shift_audit["ood_counts"]["train_frac_pal_gt_0.2"], "vs", shift_audit["ood_counts"]["test_T_frac_pal_gt_0.2"])
    print("Train 08..12 last_word in 00..07:", mirror_audit["train_08_12_last_word_in_00_07"], "/", mirror_audit["train_08_12_total_queries"])
    print("Test_T last_word in support:", mirror_audit["test_T_last_word_in_support"], "/", mirror_audit["test_T_queries"])
    print("Test_TR last_word in train 13 rows:", mirror_audit["test_TR_last_word_in_train_13_rows"], "/", mirror_audit["test_TR_queries"])
    print("Pos0 determinism (train / test):", det_state["train_sample"]["pos0_determinism_rate"], "/", det_state["test_support_all"]["pos0_determinism_rate"])
    print("Collisions (test_T vs train full pos0>=3):", collisions["test_T_vs_train_full_shared_pos0_agreement_count"])
    print("Collisions (within train non-id pos0>=3):", collisions["within_train_full_shared_pos0_agreement_ge3_count"])
    print("Saved all audit artifacts to:", config.AUDIT_DIR)


if __name__ == "__main__":
    main()
