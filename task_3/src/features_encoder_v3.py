"""FAQ #18 & #13 compliant V3 packed multi-query feature extractor with exact stop-terminated masking."""

from __future__ import annotations

import string
from collections import Counter
from typing import Any, Sequence

import torch

LETTERS: str = string.ascii_lowercase
CHAR_TO_OUT_ID: dict[str, int] = {c: i for i, c in enumerate(LETTERS)}
OUT_ID_TO_CHAR: tuple[str, ...] = tuple(LETTERS)
STOP_ID: int = 26
OUT_VOCAB_SIZE: int = 27  # 0..25 = 'a'..'z', 26 = <STOP>

PAD_ID: int = 0
CLS_ID: int = 1
S_ID: int = 2
EQ_ID: int = 3
W_ID: int = 4
Q_ID: int = 5
MASK_ID: int = 6
LETTER_OFFSET: int = 7
ENC_VOCAB_SIZE: int = LETTER_OFFSET + 26  # 33

TARGET_SLOTS: int = 20
AUX_SLOTS: int = 12

ROLE_STRUCT: int = 0
ROLE_SUP_IN: int = 1
ROLE_SUP_OUT: int = 2
ROLE_QRY_IN: int = 3
ROLE_QRY_AUX_SLOT: int = 4
ROLE_QRY_TGT_SLOT: int = 5

NUM_CAT_FEATS_V3: int = 24
CAT_FEAT_SIZES_V3: tuple[int, ...] = (
    6,   # 0: role_id
    16,  # 1: word_idx (0..15)
    24,  # 2: char_idx (0..23)
    24,  # 3: rev_char_idx (0..22, 23=NA)
    24,  # 4: word_len (0..23)
    25,  # 5: len_diff (clamp(out-in, -8, 15)+8 -> 0..23, 24=NA)
    5,   # 6: char_class (0=non-letter/mask, 1=low_vow, 2=high_vow, 3=sonorant, 4=other)
    27,  # 7: shift_same ((ow[i]-iw[i])%26 -> 0..25, 26=NA)
    27,  # 8: shift_rev ((ow[i]-iw[-1-i])%26 -> 0..25, 26=NA)
    27,  # 9: shift_end ((ow[i]-iw[len_in-len_out+i])%26 -> 0..25, 26=NA)
    27,  # 10: aligned_in_char (0..25, 26=NA)
    27,  # 11: aligned_rev_char (0..25, 26=NA)
    27,  # 12: prev_char_in_word (0..25, 26=NA)
    27,  # 13: next_char_in_word (0..25, 26=NA)
    27,  # 14: prev_word_last_char (0..25, 26=NA)
    27,  # 15: first_cons_char (0..25, 26=NA)
    27,  # 16: last_vow_char (0..25, 26=NA)
    4,   # 17: in_first_syl_flag (0=NA, 1=in_first_syl, 2=post_first_syl_boundary, 3=tail)
    24,  # 18: prev_word_len (0..23)
    12,  # 19: prev_word_vow_cnt (0..11)
    4,   # 20: word_repeat_in_sent (0..3)
    4,   # 21: word_seen_in_sup (0..3)
    6,   # 22: char_occ_in_word (0..5)
    27,  # 23: prev_word_first_char (0..25, 26=NA)
)

# [w_let, w_vow, w_hvow, w_cons, w_cpos_spaces, w_idx, c_let, c_vow, c_hvow, c_cons, c_cpos_spaces, c_syl_in_sent]
NUM_COUNTERS_V3: int = 12

_LOW_VOWELS = frozenset("aeo")
_HIGH_VOWELS = frozenset("iu")
_VOWELS = _LOW_VOWELS | _HIGH_VOWELS
_SONORANT_CONS = frozenset("bdglmnrwy")

_NA_REV = 23
_NA_DIFF = 24
_NA_CHAR = 26


def _char_class(ch: str) -> int:
    if ch in _LOW_VOWELS:
        return 1
    if ch in _HIGH_VOWELS:
        return 2
    if ch in _SONORANT_CONS:
        return 3
    if ch in CHAR_TO_OUT_ID:
        return 4
    return 0


def _word_morphology(iw: str) -> tuple[int, int, list[int], list[int]]:
    """Extract first consonant, last vowel, syllable-boundary flags, and prior char occurrence counts."""
    first_cons = _NA_CHAR
    last_vow = _NA_CHAR
    first_vow_idx = len(iw)
    char_counts: dict[str, int] = {}
    prior_occ: list[int] = []

    for idx, ch in enumerate(iw):
        cnt = char_counts.get(ch, 0)
        prior_occ.append(min(cnt, 5))
        char_counts[ch] = cnt + 1
        if ch in _VOWELS:
            last_vow = CHAR_TO_OUT_ID[ch]
            if first_vow_idx == len(iw):
                first_vow_idx = idx
        elif first_cons == _NA_CHAR and ch in CHAR_TO_OUT_ID:
            first_cons = CHAR_TO_OUT_ID[ch]

    syl_flags: list[int] = []
    for idx in range(len(iw)):
        if idx <= first_vow_idx:
            syl_flags.append(1)
        elif idx == first_vow_idx + 1:
            syl_flags.append(2)
        else:
            syl_flags.append(3)
    return first_cons, last_vow, syl_flags, prior_occ


def _compute_input_word_prefixes_v3(
    in_words: Sequence[str],
) -> list[tuple[tuple[int, int, int, int, int, int, int], list[tuple[int, int, int, int, int, int]]]]:
    """Compute strictly left-to-right input sentence counts including spaces & syllable onsets."""
    w_let = 0
    w_vow = 0
    w_hvow = 0
    w_cons = 0
    w_syl = 0
    out: list[tuple[tuple[int, int, int, int, int, int, int], list[tuple[int, int, int, int, int, int]]]] = []

    for w_i, w in enumerate(in_words):
        w_start = (w_let, w_vow, w_hvow, w_cons, w_let + w_i, w_i, w_syl)
        c_let, c_vow, c_hvow, c_cons, c_syl = w_let, w_vow, w_hvow, w_cons, w_syl
        prev_was_vow = False
        char_prefixes: list[tuple[int, int, int, int, int, int]] = []
        for ch in w:
            char_prefixes.append((c_let, c_vow, c_hvow, c_cons, c_let + w_i, c_syl))
            c_let += 1
            if ch in _VOWELS:
                c_vow += 1
                if not prev_was_vow:
                    c_syl += 1
                prev_was_vow = True
                if ch in _HIGH_VOWELS:
                    c_hvow += 1
            else:
                c_cons += 1
                prev_was_vow = False
        char_prefixes.append((c_let, c_vow, c_hvow, c_cons, c_let + w_i, c_syl))
        out.append((w_start, char_prefixes))
        w_let, w_vow, w_hvow, w_cons, w_syl = c_let, c_vow, c_hvow, c_cons, c_syl

    return out


def _na_struct_cat_row(
    role_id: int = ROLE_STRUCT,
    word_idx: int = 0,
    in_wlen_c: int = 0,
    diff_c: int = _NA_DIFF,
    prev_lc: int = _NA_CHAR,
    first_cons: int = _NA_CHAR,
    last_vow: int = _NA_CHAR,
    prev_wlen: int = 0,
    prev_wvow: int = 0,
    rep_in_sent: int = 0,
    seen_in_sup: int = 0,
    prev_fc: int = _NA_CHAR,
) -> list[int]:
    return [
        role_id, word_idx, 0, _NA_REV, in_wlen_c, diff_c, 0,
        _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
        _NA_CHAR, _NA_CHAR, prev_lc, first_cons, last_vow, 0,
        prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, 0, prev_fc,
    ]


def _append_tok_v3(
    tokens: list[int],
    cats: list[list[int]],
    cnts: list[list[int]],
    tok_id: int,
    cat_row: list[int],
    cnt_row: list[int],
) -> int:
    idx = len(tokens)
    tokens.append(tok_id)
    cats.append(cat_row)
    cnts.append(cnt_row)
    return idx


def _encode_word_targets_and_mask(word: str, n_slots: int) -> tuple[list[int], list[float]]:
    """Return targets [0..25, STOP=26] and exact stop-terminated mask (1.0 for s <= L, 0.0 for s > L)."""
    trimmed = word.strip()[:n_slots]
    w_len = len(trimmed)
    targets = [CHAR_TO_OUT_ID[ch] for ch in trimmed] + [STOP_ID] * (n_slots - w_len)
    active_mask = [1.0 if s <= w_len else 0.0 for s in range(n_slots)]
    return targets, active_mask


def decode_encoder_word(char_ids: Sequence[int]) -> str:
    """Convert slot class IDs [0..25, STOP_ID=26] into a lowercase string stopping at first STOP."""
    chars: list[str] = []
    for cid in char_ids:
        cid_i = int(cid)
        if cid_i == STOP_ID or cid_i < 0 or cid_i >= 26:
            break
        chars.append(OUT_ID_TO_CHAR[cid_i])
    return "".join(chars)


def _encode_support_sentence_v3(
    inp: str,
    out: str,
    sup_word_counts: Counter[str],
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    in_words = inp.strip().split(" ")
    out_words = out.strip().split(" ")
    assert len(in_words) == len(out_words) and len(in_words) > 0, (
        f"Support word alignment mismatch: {len(in_words)} vs {len(out_words)}"
    )

    prefixes = _compute_input_word_prefixes_v3(in_words)
    tokens: list[int] = []
    cats: list[list[int]] = []
    cnts: list[list[int]] = []
    seen_in_sent: dict[str, int] = {}

    _append_tok_v3(tokens, cats, cnts, S_ID, _na_struct_cat_row(), [0] * NUM_COUNTERS_V3)

    for w_i, (iw, ow) in enumerate(zip(in_words, out_words)):
        w_clamped = min(w_i, 15)
        len_iw = len(iw)
        len_ow = len(ow)
        in_wlen_c = min(len_iw, 23)
        out_wlen_c = min(len_ow, 23)
        diff_c = min(max(len_ow - len_iw, -8), 15) + 8

        if w_i > 0:
            pw = in_words[w_i - 1]
            prev_fc = CHAR_TO_OUT_ID[pw[0]]
            prev_lc = CHAR_TO_OUT_ID[pw[-1]]
            prev_wlen = min(len(pw), 23)
            prev_wvow = min(sum(1 for ch in pw if ch in _VOWELS), 11)
        else:
            prev_fc = _NA_CHAR
            prev_lc = _NA_CHAR
            prev_wlen = 0
            prev_wvow = 0

        rep_in_sent = min(seen_in_sent.get(iw, 0), 3)
        seen_in_sent[iw] = seen_in_sent.get(iw, 0) + 1
        seen_in_sup = min(sup_word_counts.get(iw, 0), 3)

        first_cons, last_vow, syl_flags, prior_occ = _word_morphology(iw)

        w_st, c_pref = prefixes[w_i]
        w_end = c_pref[-1]
        in_end_cnt = [
            w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5],
            w_end[0], w_end[1], w_end[2], w_end[3], w_end[4], w_end[5],
        ]

        for c_i, ch in enumerate(iw):
            cp = c_pref[c_i]
            p_ch = CHAR_TO_OUT_ID[iw[c_i - 1]] if c_i > 0 else _NA_CHAR
            n_ch = CHAR_TO_OUT_ID[iw[c_i + 1]] if (c_i + 1) < len_iw else _NA_CHAR
            _append_tok_v3(
                tokens,
                cats,
                cnts,
                LETTER_OFFSET + CHAR_TO_OUT_ID[ch],
                [
                    ROLE_SUP_IN, w_clamped, min(c_i, 23), min(len_iw - 1 - c_i, 22),
                    in_wlen_c, _NA_DIFF, _char_class(ch),
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                    p_ch, n_ch, prev_lc, first_cons, last_vow, syl_flags[c_i],
                    prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prior_occ[c_i], prev_fc,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v3(
            tokens,
            cats,
            cnts,
            EQ_ID,
            _na_struct_cat_row(
                ROLE_STRUCT, w_clamped, in_wlen_c, diff_c, prev_lc, first_cons, last_vow,
                prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prev_fc,
            ),
            in_end_cnt,
        )

        for c_i, ch in enumerate(ow):
            cp = c_pref[min(c_i, len_iw - 1)]
            out_code = CHAR_TO_OUT_ID[ch]
            if c_i < len_iw:
                in_same = CHAR_TO_OUT_ID[iw[c_i]]
                in_rev = CHAR_TO_OUT_ID[iw[len_iw - 1 - c_i]]
                sh_same = (out_code - in_same) % 26
                sh_rev = (out_code - in_rev) % 26
                p_in = CHAR_TO_OUT_ID[iw[c_i - 1]] if c_i > 0 else _NA_CHAR
                n_in = CHAR_TO_OUT_ID[iw[c_i + 1]] if (c_i + 1) < len_iw else _NA_CHAR
                s_flg = syl_flags[c_i]
                c_occ = prior_occ[c_i]
            else:
                in_same = _NA_CHAR
                in_rev = _NA_CHAR
                sh_same = _NA_CHAR
                sh_rev = _NA_CHAR
                p_in = CHAR_TO_OUT_ID[iw[c_i - 1]] if (c_i - 1) < len_iw and c_i > 0 else _NA_CHAR
                n_in = _NA_CHAR
                s_flg = 0
                c_occ = 0

            j_end = len_iw - len_ow + c_i
            sh_end = (out_code - CHAR_TO_OUT_ID[iw[j_end]]) % 26 if (0 <= j_end < len_iw) else _NA_CHAR

            _append_tok_v3(
                tokens,
                cats,
                cnts,
                LETTER_OFFSET + out_code,
                [
                    ROLE_SUP_OUT, w_clamped, min(c_i, 23), min(len_ow - 1 - c_i, 22),
                    out_wlen_c, diff_c, _char_class(ch),
                    sh_same, sh_rev, sh_end, in_same, in_rev,
                    p_in, n_in, prev_lc, first_cons, last_vow, s_flg,
                    prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, c_occ, prev_fc,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v3(
            tokens,
            cats,
            cnts,
            W_ID,
            _na_struct_cat_row(
                ROLE_STRUCT, w_clamped, in_wlen_c, _NA_DIFF, prev_lc, first_cons, last_vow,
                prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prev_fc,
            ),
            in_end_cnt,
        )

    return tokens, cats, cnts


def _encode_single_query_v3(
    query_input: str,
    query_output: str | None,
    sup_word_counts: Counter[str],
) -> dict[str, Any]:
    q_in_words = query_input.strip().split(" ")
    k_words = len(q_in_words)
    assert k_words >= 1 and q_in_words[0] != ""

    q_out_words: list[str] | None = None
    if query_output is not None:
        q_out_words = query_output.strip().split(" ")
        assert len(q_out_words) == k_words, f"Query word mismatch: {k_words} vs {len(q_out_words)}"

    q_prefixes = _compute_input_word_prefixes_v3(q_in_words)
    qry_toks: list[int] = []
    qry_cats: list[list[int]] = []
    qry_cnts: list[list[int]] = []
    aux_rel_pos: list[int] = []
    aux_targets: list[int] = []
    aux_masks: list[float] = []
    tgt_rel_pos: list[int] = []
    seen_in_sent: dict[str, int] = {}

    q_rel_idx = _append_tok_v3(qry_toks, qry_cats, qry_cnts, Q_ID, _na_struct_cat_row(), [0] * NUM_COUNTERS_V3)

    for w_i, iw in enumerate(q_in_words):
        is_last = (w_i == k_words - 1)
        w_clamped = min(w_i, 15)
        len_iw = len(iw)
        in_wlen_c = min(len_iw, 23)

        if w_i > 0:
            pw = q_in_words[w_i - 1]
            prev_fc = CHAR_TO_OUT_ID[pw[0]]
            prev_lc = CHAR_TO_OUT_ID[pw[-1]]
            prev_wlen = min(len(pw), 23)
            prev_wvow = min(sum(1 for ch in pw if ch in _VOWELS), 11)
        else:
            prev_fc = _NA_CHAR
            prev_lc = _NA_CHAR
            prev_wlen = 0
            prev_wvow = 0

        rep_in_sent = min(seen_in_sent.get(iw, 0), 3)
        seen_in_sent[iw] = seen_in_sent.get(iw, 0) + 1
        seen_in_sup = min(sup_word_counts.get(iw, 0), 3)

        first_cons, last_vow, syl_flags, prior_occ = _word_morphology(iw)

        w_st, c_pref = q_prefixes[w_i]
        w_end = c_pref[-1]
        in_end_cnt = [
            w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5],
            w_end[0], w_end[1], w_end[2], w_end[3], w_end[4], w_end[5],
        ]

        for c_i, ch in enumerate(iw):
            cp = c_pref[c_i]
            p_ch = CHAR_TO_OUT_ID[iw[c_i - 1]] if c_i > 0 else _NA_CHAR
            n_ch = CHAR_TO_OUT_ID[iw[c_i + 1]] if (c_i + 1) < len_iw else _NA_CHAR
            _append_tok_v3(
                qry_toks,
                qry_cats,
                qry_cnts,
                LETTER_OFFSET + CHAR_TO_OUT_ID[ch],
                [
                    ROLE_QRY_IN, w_clamped, min(c_i, 23), min(len_iw - 1 - c_i, 22),
                    in_wlen_c, _NA_DIFF, _char_class(ch),
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                    p_ch, n_ch, prev_lc, first_cons, last_vow, syl_flags[c_i],
                    prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prior_occ[c_i], prev_fc,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v3(
            qry_toks,
            qry_cats,
            qry_cnts,
            EQ_ID,
            _na_struct_cat_row(
                ROLE_STRUCT, w_clamped, in_wlen_c, _NA_DIFF, prev_lc, first_cons, last_vow,
                prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prev_fc,
            ),
            in_end_cnt,
        )

        n_slots = TARGET_SLOTS if is_last else AUX_SLOTS
        slot_role = ROLE_QRY_TGT_SLOT if is_last else ROLE_QRY_AUX_SLOT
        slot_tgts, slot_msk = (
            _encode_word_targets_and_mask(q_out_words[w_i], n_slots)
            if q_out_words is not None
            else (None, None)
        )

        for s_i in range(n_slots):
            cp = c_pref[min(s_i, len_iw - 1)]
            if s_i < len_iw:
                al_in = CHAR_TO_OUT_ID[iw[s_i]]
                al_rev = CHAR_TO_OUT_ID[iw[len_iw - 1 - s_i]]
                p_in = CHAR_TO_OUT_ID[iw[s_i - 1]] if s_i > 0 else _NA_CHAR
                n_in = CHAR_TO_OUT_ID[iw[s_i + 1]] if (s_i + 1) < len_iw else _NA_CHAR
                s_flg = syl_flags[s_i]
                c_occ = prior_occ[s_i]
            else:
                al_in = _NA_CHAR
                al_rev = _NA_CHAR
                p_in = CHAR_TO_OUT_ID[iw[s_i - 1]] if (s_i - 1) < len_iw and s_i > 0 else _NA_CHAR
                n_in = _NA_CHAR
                s_flg = 0
                c_occ = 0

            rel_idx = _append_tok_v3(
                qry_toks,
                qry_cats,
                qry_cnts,
                MASK_ID,
                [
                    slot_role, w_clamped, s_i, _NA_REV, in_wlen_c, _NA_DIFF, 0,
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, al_in, al_rev,
                    p_in, n_in, prev_lc, first_cons, last_vow, s_flg,
                    prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, c_occ, prev_fc,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )
            if is_last:
                tgt_rel_pos.append(rel_idx)
            elif slot_tgts is not None and slot_msk is not None:
                aux_rel_pos.append(rel_idx)
                aux_targets.append(slot_tgts[s_i])
                aux_masks.append(slot_msk[s_i])

        _append_tok_v3(
            qry_toks,
            qry_cats,
            qry_cnts,
            W_ID,
            _na_struct_cat_row(
                ROLE_STRUCT, w_clamped, in_wlen_c, _NA_DIFF, prev_lc, first_cons, last_vow,
                prev_wlen, prev_wvow, rep_in_sent, seen_in_sup, prev_fc,
            ),
            in_end_cnt,
        )

    out: dict[str, Any] = {
        "toks": qry_toks,
        "cats": qry_cats,
        "cnts": qry_cnts,
        "q_rel_pos": q_rel_idx,
        "tgt_rel_pos": tgt_rel_pos,
    }
    if q_out_words is not None:
        last_out = q_out_words[-1]
        t_chars, t_msk = _encode_word_targets_and_mask(last_out, TARGET_SLOTS)
        out["target_chars"] = t_chars
        out["target_active_mask"] = t_msk
        out["target_len"] = min(len(last_out), TARGET_SLOTS)
        out["aux_rel_pos"] = aux_rel_pos
        out["aux_targets"] = aux_targets
        out["aux_masks"] = aux_masks
    return out


def encode_packed_v3_episode(
    support_pairs: Sequence[tuple[str, str]],
    query_inputs: Sequence[str],
    query_outputs: Sequence[str] | None = None,
    max_seq_len: int = 2560,
) -> dict[str, Any]:
    """Encode packed multi-query bidirectional V3 episode with zero target leakage."""
    n_q = len(query_inputs)
    assert n_q >= 1
    if query_outputs is not None:
        assert len(query_outputs) == n_q

    sup_word_counts: Counter[str] = Counter()
    for s_inp, _ in support_pairs:
        for w in s_inp.strip().split(" "):
            if w:
                sup_word_counts[w] += 1

    sup_toks: list[int] = [CLS_ID]
    sup_cats: list[list[int]] = [_na_struct_cat_row()]
    sup_cnts: list[list[int]] = [[0] * NUM_COUNTERS_V3]

    for s_inp, s_out in support_pairs:
        st, sc, sn = _encode_support_sentence_v3(s_inp, s_out, sup_word_counts)
        sup_toks.extend(st)
        sup_cats.extend(sc)
        sup_cnts.extend(sn)

    all_qry_toks: list[int] = []
    all_qry_cats: list[list[int]] = []
    all_qry_cnts: list[list[int]] = []
    q_rel_positions: list[int] = []
    tgt_rel_positions: list[list[int]] = []
    target_chars_list: list[list[int]] = []
    target_mask_list: list[list[float]] = []
    target_len_list: list[int] = []
    aux_rel_pos_all: list[int] = []
    aux_targets_all: list[int] = []
    aux_masks_all: list[float] = []

    for q_idx, q_inp in enumerate(query_inputs):
        q_out = query_outputs[q_idx] if query_outputs is not None else None
        q_enc = _encode_single_query_v3(q_inp, q_out, sup_word_counts)
        q_base = len(all_qry_toks)
        all_qry_toks.extend(q_enc["toks"])
        all_qry_cats.extend(q_enc["cats"])
        all_qry_cnts.extend(q_enc["cnts"])
        q_rel_positions.append(q_base + int(q_enc["q_rel_pos"]))
        tgt_rel_positions.append([q_base + int(p) for p in q_enc["tgt_rel_pos"]])

        if q_out is not None:
            target_chars_list.append(q_enc["target_chars"])
            target_mask_list.append(q_enc["target_active_mask"])
            target_len_list.append(int(q_enc["target_len"]))
            aux_rel_pos_all.extend([q_base + int(p) for p in q_enc["aux_rel_pos"]])
            aux_targets_all.extend(q_enc["aux_targets"])
            aux_masks_all.extend(q_enc["aux_masks"])

    assert 1 + len(all_qry_toks) <= max_seq_len, (
        f"Queries alone exceed max_seq_len={max_seq_len}: {1 + len(all_qry_toks)}"
    )
    if len(sup_toks) + len(all_qry_toks) > max_seq_len:
        keep_sup_body = max(0, max_seq_len - 1 - len(all_qry_toks))
        if keep_sup_body > 0:
            sup_toks = [sup_toks[0]] + sup_toks[len(sup_toks) - keep_sup_body :]
            sup_cats = [sup_cats[0]] + sup_cats[len(sup_cats) - keep_sup_body :]
            sup_cnts = [sup_cnts[0]] + sup_cnts[len(sup_cnts) - keep_sup_body :]
        else:
            sup_toks = sup_toks[:1]
            sup_cats = sup_cats[:1]
            sup_cnts = sup_cnts[:1]

    offset = len(sup_toks)
    input_ids = sup_toks + all_qry_toks
    cat_feats = sup_cats + all_qry_cats
    counters = sup_cnts + all_qry_cnts
    assert len(input_ids) <= max_seq_len

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "cat_feats": cat_feats,
        "counters": counters,
        "q_tok_pos": [offset + p for p in q_rel_positions],
        "target_slot_pos": [[offset + p for p in row] for row in tgt_rel_positions],
    }
    if query_outputs is not None:
        out["target_chars"] = target_chars_list
        out["target_active_mask"] = target_mask_list
        out["target_len"] = target_len_list
        out["aux_slot_pos"] = [offset + p for p in aux_rel_pos_all]
        out["aux_slot_targets"] = aux_targets_all
        out["aux_slot_mask"] = aux_masks_all
    return out


def collate_packed_v3_batch(
    batch: Sequence[dict[str, Any]],
    max_seq_len: int = 2560,
    pad_to_multiple: int = 64,
) -> dict[str, torch.Tensor]:
    """Collate packed multi-query V3 examples with multiple-of-64 sequence padding."""
    max_len = min(max_seq_len, max(len(item["input_ids"]) for item in batch))
    if pad_to_multiple > 1:
        max_len = min(max_seq_len, ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple)

    bsz = len(batch)
    max_q = max(len(item["q_tok_pos"]) for item in batch)

    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    cat_feats = torch.zeros((bsz, max_len, NUM_CAT_FEATS_V3), dtype=torch.long)
    cat_feats[:, :, 3] = _NA_REV
    cat_feats[:, :, 5] = _NA_DIFF
    for col in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23):
        cat_feats[:, :, col] = _NA_CHAR

    counters = torch.zeros((bsz, max_len, NUM_COUNTERS_V3), dtype=torch.long)
    key_padding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    query_valid_mask = torch.zeros((bsz, max_q), dtype=torch.bool)
    q_tok_pos = torch.zeros((bsz, max_q), dtype=torch.long)
    target_slot_pos = torch.zeros((bsz, max_q, TARGET_SLOTS), dtype=torch.long)

    has_targets = "target_chars" in batch[0]
    target_chars = torch.full((bsz, max_q, TARGET_SLOTS), STOP_ID, dtype=torch.long) if has_targets else None
    target_active_mask = torch.zeros((bsz, max_q, TARGET_SLOTS), dtype=torch.float32) if has_targets else None
    target_len = torch.full((bsz, max_q), -100, dtype=torch.long) if has_targets else None
    aux_targets_full = torch.full((bsz, max_len), -100, dtype=torch.long) if has_targets else None
    aux_mask_full = torch.zeros((bsz, max_len), dtype=torch.float32) if has_targets else None

    for i, item in enumerate(batch):
        n = min(max_len, len(item["input_ids"]))
        input_ids[i, :n] = torch.tensor(item["input_ids"][:n], dtype=torch.long)
        cat_feats[i, :n] = torch.tensor(item["cat_feats"][:n], dtype=torch.long)
        counters[i, :n] = torch.tensor(item["counters"][:n], dtype=torch.long)
        key_padding_mask[i, :n] = True

        q_n = len(item["q_tok_pos"])
        query_valid_mask[i, :q_n] = True
        q_tok_pos[i, :q_n] = torch.tensor(item["q_tok_pos"], dtype=torch.long)
        target_slot_pos[i, :q_n] = torch.tensor(item["target_slot_pos"], dtype=torch.long)

        if has_targets:
            assert (
                target_chars is not None
                and target_active_mask is not None
                and target_len is not None
                and aux_targets_full is not None
                and aux_mask_full is not None
            )
            target_chars[i, :q_n] = torch.tensor(item["target_chars"], dtype=torch.long)
            target_active_mask[i, :q_n] = torch.tensor(item["target_active_mask"], dtype=torch.float32)
            target_len[i, :q_n] = torch.tensor(item["target_len"], dtype=torch.long)
            a_pos = item["aux_slot_pos"]
            a_tgt = item["aux_slot_targets"]
            a_msk = item["aux_slot_mask"]
            if a_pos:
                pos_t = torch.tensor(a_pos, dtype=torch.long)
                aux_targets_full[i, pos_t] = torch.tensor(a_tgt, dtype=torch.long)
                aux_mask_full[i, pos_t] = torch.tensor(a_msk, dtype=torch.float32)

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "cat_feats": cat_feats,
        "counters": counters,
        "key_padding_mask": key_padding_mask,
        "query_valid_mask": query_valid_mask,
        "q_tok_pos": q_tok_pos,
        "target_slot_pos": target_slot_pos,
    }
    if has_targets:
        assert (
            target_chars is not None
            and target_active_mask is not None
            and target_len is not None
            and aux_targets_full is not None
            and aux_mask_full is not None
        )
        out["target_chars"] = target_chars
        out["target_active_mask"] = target_active_mask
        out["target_len"] = target_len
        out["aux_targets_full"] = aux_targets_full
        out["aux_mask_full"] = aux_mask_full
    return out
