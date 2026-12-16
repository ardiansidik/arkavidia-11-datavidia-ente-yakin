"""FAQ #18 & #13 compliant V2 automatic cipher feature extractor with active-slot weighting."""

from __future__ import annotations

import string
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
AUX_SLOTS: int = 16
INACTIVE_STOP_WEIGHT: float = 0.10

ROLE_STRUCT: int = 0
ROLE_SUP_IN: int = 1
ROLE_SUP_OUT: int = 2
ROLE_QRY_IN: int = 3
ROLE_QRY_AUX_SLOT: int = 4
ROLE_QRY_TGT_SLOT: int = 5

NUM_CAT_FEATS_V2: int = 18
CAT_FEAT_SIZES_V2: tuple[int, ...] = (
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
)

# [w_let, w_vow, w_hvow, w_cons, w_cpos_spaces, w_idx, c_let, c_vow, c_hvow, c_cons, c_cpos_spaces, c_syl_in_sent]
NUM_COUNTERS_V2: int = 12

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


def _word_morphology(iw: str) -> tuple[int, int, list[int]]:
    """Extract first consonant ID, last vowel ID, and syllable-boundary flags strictly from input word."""
    first_cons = _NA_CHAR
    last_vow = _NA_CHAR
    first_vow_idx = len(iw)

    for idx, ch in enumerate(iw):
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
    return first_cons, last_vow, syl_flags


def _compute_input_word_prefixes_v2(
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


def _append_tok_v2(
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


def _encode_word_targets_and_weights(word: str, n_slots: int) -> tuple[list[int], list[float]]:
    trimmed = word.strip()[:n_slots]
    w_len = len(trimmed)
    targets = [CHAR_TO_OUT_ID[ch] for ch in trimmed] + [STOP_ID] * (n_slots - w_len)
    weights = [1.0 if s <= w_len else INACTIVE_STOP_WEIGHT for s in range(n_slots)]
    return targets, weights


def decode_encoder_word(char_ids: Sequence[int]) -> str:
    """Convert slot class IDs [0..25, STOP_ID=26] into a lowercase string stopping at first STOP."""
    chars: list[str] = []
    for cid in char_ids:
        cid_i = int(cid)
        if cid_i == STOP_ID or cid_i < 0 or cid_i >= 26:
            break
        chars.append(OUT_ID_TO_CHAR[cid_i])
    return "".join(chars)


def _encode_support_sentence_v2(
    inp: str,
    out: str,
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    in_words = inp.strip().split(" ")
    out_words = out.strip().split(" ")
    assert len(in_words) == len(out_words) and len(in_words) > 0, (
        f"Support word alignment mismatch: {len(in_words)} vs {len(out_words)}"
    )

    prefixes = _compute_input_word_prefixes_v2(in_words)
    tokens: list[int] = []
    cats: list[list[int]] = []
    cnts: list[list[int]] = []

    na_struct_cat = [
        ROLE_STRUCT, 0, 0, _NA_REV, 0, _NA_DIFF, 0,
        _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
        _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, 0,
    ]
    _append_tok_v2(tokens, cats, cnts, S_ID, na_struct_cat, [0] * NUM_COUNTERS_V2)

    for w_i, (iw, ow) in enumerate(zip(in_words, out_words)):
        w_clamped = min(w_i, 15)
        len_iw = len(iw)
        len_ow = len(ow)
        in_wlen_c = min(len_iw, 23)
        out_wlen_c = min(len_ow, 23)
        diff_c = min(max(len_ow - len_iw, -8), 15) + 8
        prev_lc = CHAR_TO_OUT_ID[in_words[w_i - 1][-1]] if w_i > 0 else _NA_CHAR
        first_cons, last_vow, syl_flags = _word_morphology(iw)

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
            _append_tok_v2(
                tokens,
                cats,
                cnts,
                LETTER_OFFSET + CHAR_TO_OUT_ID[ch],
                [
                    ROLE_SUP_IN, w_clamped, min(c_i, 23), min(len_iw - 1 - c_i, 22),
                    in_wlen_c, _NA_DIFF, _char_class(ch),
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                    p_ch, n_ch, prev_lc, first_cons, last_vow, syl_flags[c_i],
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v2(
            tokens,
            cats,
            cnts,
            EQ_ID,
            [
                ROLE_STRUCT, w_clamped, 0, _NA_REV, in_wlen_c, diff_c, 0,
                _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                _NA_CHAR, _NA_CHAR, prev_lc, first_cons, last_vow, 0,
            ],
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
            else:
                in_same = _NA_CHAR
                in_rev = _NA_CHAR
                sh_same = _NA_CHAR
                sh_rev = _NA_CHAR
                p_in = CHAR_TO_OUT_ID[iw[c_i - 1]] if (c_i - 1) < len_iw and c_i > 0 else _NA_CHAR
                n_in = _NA_CHAR
                s_flg = 0

            j_end = len_iw - len_ow + c_i
            sh_end = (out_code - CHAR_TO_OUT_ID[iw[j_end]]) % 26 if (0 <= j_end < len_iw) else _NA_CHAR

            _append_tok_v2(
                tokens,
                cats,
                cnts,
                LETTER_OFFSET + out_code,
                [
                    ROLE_SUP_OUT, w_clamped, min(c_i, 23), min(len_ow - 1 - c_i, 22),
                    out_wlen_c, diff_c, _char_class(ch),
                    sh_same, sh_rev, sh_end, in_same, in_rev,
                    p_in, n_in, prev_lc, first_cons, last_vow, s_flg,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v2(
            tokens,
            cats,
            cnts,
            W_ID,
            [
                ROLE_STRUCT, w_clamped, 0, _NA_REV, in_wlen_c, _NA_DIFF, 0,
                _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                _NA_CHAR, _NA_CHAR, prev_lc, first_cons, last_vow, 0,
            ],
            in_end_cnt,
        )

    return tokens, cats, cnts


def encode_pure_encoder_v2_example(
    support_pairs: Sequence[tuple[str, str]],
    query_input: str,
    query_output: str | None = None,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Encode V2 bidirectional support + query features with zero leakage & active-slot weights."""
    sup_toks: list[int] = [CLS_ID]
    sup_cats: list[list[int]] = [[
        ROLE_STRUCT, 0, 0, _NA_REV, 0, _NA_DIFF, 0,
        _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
        _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, 0,
    ]]
    sup_cnts: list[list[int]] = [[0] * NUM_COUNTERS_V2]

    for s_inp, s_out in support_pairs:
        st, sc, sn = _encode_support_sentence_v2(s_inp, s_out)
        sup_toks.extend(st)
        sup_cats.extend(sc)
        sup_cnts.extend(sn)

    q_in_words = query_input.strip().split(" ")
    k_words = len(q_in_words)
    assert k_words >= 1 and q_in_words[0] != ""

    q_out_words: list[str] | None = None
    if query_output is not None:
        q_out_words = query_output.strip().split(" ")
        assert len(q_out_words) == k_words, f"Query word mismatch: {k_words} vs {len(q_out_words)}"

    q_prefixes = _compute_input_word_prefixes_v2(q_in_words)
    qry_toks: list[int] = []
    qry_cats: list[list[int]] = []
    qry_cnts: list[list[int]] = []
    aux_rel_pos: list[int] = []
    aux_targets: list[int] = []
    aux_weights: list[float] = []
    tgt_rel_pos: list[int] = []

    _append_tok_v2(
        qry_toks,
        qry_cats,
        qry_cnts,
        Q_ID,
        [
            ROLE_STRUCT, 0, 0, _NA_REV, 0, _NA_DIFF, 0,
            _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
            _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, 0,
        ],
        [0] * NUM_COUNTERS_V2,
    )

    for w_i, iw in enumerate(q_in_words):
        is_last = (w_i == k_words - 1)
        w_clamped = min(w_i, 15)
        len_iw = len(iw)
        in_wlen_c = min(len_iw, 23)
        prev_lc = CHAR_TO_OUT_ID[q_in_words[w_i - 1][-1]] if w_i > 0 else _NA_CHAR
        first_cons, last_vow, syl_flags = _word_morphology(iw)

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
            _append_tok_v2(
                qry_toks,
                qry_cats,
                qry_cnts,
                LETTER_OFFSET + CHAR_TO_OUT_ID[ch],
                [
                    ROLE_QRY_IN, w_clamped, min(c_i, 23), min(len_iw - 1 - c_i, 22),
                    in_wlen_c, _NA_DIFF, _char_class(ch),
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                    p_ch, n_ch, prev_lc, first_cons, last_vow, syl_flags[c_i],
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )

        _append_tok_v2(
            qry_toks,
            qry_cats,
            qry_cnts,
            EQ_ID,
            [
                ROLE_STRUCT, w_clamped, 0, _NA_REV, in_wlen_c, _NA_DIFF, 0,
                _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                _NA_CHAR, _NA_CHAR, prev_lc, first_cons, last_vow, 0,
            ],
            in_end_cnt,
        )

        n_slots = TARGET_SLOTS if is_last else AUX_SLOTS
        slot_role = ROLE_QRY_TGT_SLOT if is_last else ROLE_QRY_AUX_SLOT
        slot_tgts, slot_wts = (
            _encode_word_targets_and_weights(q_out_words[w_i], n_slots)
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
            else:
                al_in = _NA_CHAR
                al_rev = _NA_CHAR
                p_in = CHAR_TO_OUT_ID[iw[s_i - 1]] if (s_i - 1) < len_iw and s_i > 0 else _NA_CHAR
                n_in = _NA_CHAR
                s_flg = 0

            rel_idx = _append_tok_v2(
                qry_toks,
                qry_cats,
                qry_cnts,
                MASK_ID,
                [
                    slot_role, w_clamped, s_i, _NA_REV, in_wlen_c, _NA_DIFF, 0,
                    _NA_CHAR, _NA_CHAR, _NA_CHAR, al_in, al_rev,
                    p_in, n_in, prev_lc, first_cons, last_vow, s_flg,
                ],
                [w_st[0], w_st[1], w_st[2], w_st[3], w_st[4], w_st[5], cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]],
            )
            if is_last:
                tgt_rel_pos.append(rel_idx)
            elif slot_tgts is not None and slot_wts is not None:
                aux_rel_pos.append(rel_idx)
                aux_targets.append(slot_tgts[s_i])
                aux_weights.append(slot_wts[s_i])

        _append_tok_v2(
            qry_toks,
            qry_cats,
            qry_cnts,
            W_ID,
            [
                ROLE_STRUCT, w_clamped, 0, _NA_REV, in_wlen_c, _NA_DIFF, 0,
                _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR, _NA_CHAR,
                _NA_CHAR, _NA_CHAR, prev_lc, first_cons, last_vow, 0,
            ],
            in_end_cnt,
        )

    max_sup = max(1, max_seq_len - len(qry_toks))
    if len(sup_toks) > max_sup:
        sup_toks = sup_toks[:max_sup]
        sup_cats = sup_cats[:max_sup]
        sup_cnts = sup_cnts[:max_sup]

    offset = len(sup_toks)
    input_ids = sup_toks + qry_toks
    cat_feats = sup_cats + qry_cats
    counters = sup_cnts + qry_cnts
    target_slot_pos = [offset + p for p in tgt_rel_pos]
    assert len(input_ids) <= max_seq_len and len(target_slot_pos) == TARGET_SLOTS

    out: dict[str, Any] = {
        "input_ids": input_ids,
        "cat_feats": cat_feats,
        "counters": counters,
        "target_slot_pos": target_slot_pos,
    }
    if q_out_words is not None:
        last_out = q_out_words[-1]
        t_chars, t_wts = _encode_word_targets_and_weights(last_out, TARGET_SLOTS)
        out["target_chars"] = t_chars
        out["target_slot_weights"] = t_wts
        out["target_len"] = min(len(last_out), TARGET_SLOTS)
        out["aux_slot_pos"] = [offset + p for p in aux_rel_pos]
        out["aux_slot_targets"] = aux_targets
        out["aux_slot_weights"] = aux_weights
    return out


def collate_pure_encoder_v2_batch(
    batch: Sequence[dict[str, Any]],
    max_seq_len: int = 2048,
    pad_to_multiple: int = 64,
) -> dict[str, torch.Tensor]:
    """Collate V2 examples with multiple-of-64 dynamic right padding (eliminates dynamo recompiles)."""
    max_len = min(max_seq_len, max(len(item["input_ids"]) for item in batch))
    if pad_to_multiple > 1:
        max_len = min(max_seq_len, ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple)

    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    cat_feats = torch.zeros((bsz, max_len, NUM_CAT_FEATS_V2), dtype=torch.long)
    cat_feats[:, :, 3] = _NA_REV
    cat_feats[:, :, 5] = _NA_DIFF
    for col in (7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        cat_feats[:, :, col] = _NA_CHAR

    counters = torch.zeros((bsz, max_len, NUM_COUNTERS_V2), dtype=torch.long)
    key_padding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    target_slot_pos = torch.zeros((bsz, TARGET_SLOTS), dtype=torch.long)

    has_targets = "target_chars" in batch[0]
    target_chars = torch.full((bsz, TARGET_SLOTS), STOP_ID, dtype=torch.long) if has_targets else None
    target_len = torch.zeros((bsz,), dtype=torch.long) if has_targets else None
    target_slot_weights = torch.ones((bsz, TARGET_SLOTS), dtype=torch.float32) if has_targets else None
    aux_targets_full = torch.full((bsz, max_len), -100, dtype=torch.long) if has_targets else None
    aux_weights_full = torch.zeros((bsz, max_len), dtype=torch.float32) if has_targets else None

    for i, item in enumerate(batch):
        n = min(max_len, len(item["input_ids"]))
        input_ids[i, :n] = torch.tensor(item["input_ids"][:n], dtype=torch.long)
        cat_feats[i, :n] = torch.tensor(item["cat_feats"][:n], dtype=torch.long)
        counters[i, :n] = torch.tensor(item["counters"][:n], dtype=torch.long)
        key_padding_mask[i, :n] = True
        target_slot_pos[i] = torch.tensor(item["target_slot_pos"], dtype=torch.long)

        if has_targets:
            assert (
                target_chars is not None
                and target_len is not None
                and target_slot_weights is not None
                and aux_targets_full is not None
                and aux_weights_full is not None
            )
            target_chars[i] = torch.tensor(item["target_chars"], dtype=torch.long)
            target_len[i] = int(item["target_len"])
            target_slot_weights[i] = torch.tensor(item["target_slot_weights"], dtype=torch.float32)
            a_pos = item["aux_slot_pos"]
            a_tgt = item["aux_slot_targets"]
            a_wt = item["aux_slot_weights"]
            if a_pos:
                pos_t = torch.tensor(a_pos, dtype=torch.long)
                aux_targets_full[i, pos_t] = torch.tensor(a_tgt, dtype=torch.long)
                aux_weights_full[i, pos_t] = torch.tensor(a_wt, dtype=torch.float32)

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "cat_feats": cat_feats,
        "counters": counters,
        "key_padding_mask": key_padding_mask,
        "target_slot_pos": target_slot_pos,
    }
    if has_targets:
        assert (
            target_chars is not None
            and target_len is not None
            and target_slot_weights is not None
            and aux_targets_full is not None
            and aux_weights_full is not None
        )
        out["target_chars"] = target_chars
        out["target_len"] = target_len
        out["target_slot_weights"] = target_slot_weights
        out["aux_targets_full"] = aux_targets_full
        out["aux_weights_full"] = aux_weights_full
    return out
