"""Step 4j: V21 Definitive Pure-Vision Champion (Fixes Empty-Field Earthquake Leak, Fire Suburb Spill, & Farmland Volcano).

Fixes exact remaining cluster leaks audited on V20b across all 65 clusters:
  1. Adds structural building gate (`bldg >= 0.16`) to Earthquake canonical anchors so sparse rural/dike sites (`s24, s47, s48`) do not pull zero-building coastal dikes/farmlands (`s11`, `s38`, `s53`) into Earthquake.
  2. Adds `-1.15 * max(zc('sub_clean'), 0)` guard to Fire canonical anchors, preventing residential/suburban greens (`s02`, `s35`) from entering Fire anchors.
  3. Replaces mud-heavy farm bias in Volcano with stronger matte ash + `-1.65 * max(zc('farm_mix'), 0)` penalty + `-1.15 * ter_relu`, keeping pure volcanic ridges (`s06, s10, s30, s45, s62`) while rejecting farmland.
  4. Balances 6 heterogeneous pure-vision model families (`power=0.58`) with `cap_map={0:360, 1:310, 2:330, 3:240, 4:240, 5:190}`.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("POLARS_MAX_THREADS", "2")
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler

from shared.seeding import seed_everything
from task_2.src.config import ARTIFACTS_DIR, MODELS_DIR, OOF_DIR, PREDS_DIR, SEED, TARGET_CLASSES
from task_2.src.step4i_v20_champion import (
    CLS_LIST,
    add_v20_physics_cols,
    build_site_transition,
    compute_sample_class_weights,
    l2n,
    render_class_sheets,
    smooth_probs,
    train_resmlp_fold,
)

V7_DIR = ARTIFACTS_DIR / "artifacts_v7_clean"
V21_MODEL_DIR = MODELS_DIR / "v7_champ_v21"
V21_MODEL_DIR.mkdir(parents=True, exist_ok=True)
SHEET_DIR = ARTIFACTS_DIR / "eda_sheets" / "v7_final_v21"
SHEET_DIR.mkdir(parents=True, exist_ok=True)


def add_v21_physics_cols(df_m: pd.DataFrame) -> pd.DataFrame:
    """Extend V20 physics features with clean terrace-suppressed volcanic cue."""
    df_m = add_v20_physics_cols(df_m)
    farm_base = (
        df_m["r45_v7_pre_rectangular_farmland"].to_numpy()
        + (df_m["r45_v7_pre_terrace"].to_numpy() if "r45_v7_pre_terrace" in df_m.columns else 0.0)
        + (df_m["r45_v7_pre_circular_farmland"].to_numpy() if "r45_v7_pre_circular_farmland" in df_m.columns else 0.0)
    )
    volc_pure_v21 = (
        np.power(np.maximum(df_m["v20_volc_terrain"].to_numpy(), 0.0), 0.70)
        * (df_m["v7_ash_true"].to_numpy() + 0.25 * df_m["chg_mud"].to_numpy())
        * np.exp(-3.5 * df_m["r45_v7_pre_meadow"].to_numpy())
        * np.exp(-6.5 * farm_base)
        * np.exp(-3.0 * np.maximum(df_m["chg_d_exg"].to_numpy(), 0.0))
    )
    df_m["v21_volc_pure"] = volc_pure_v21.astype(np.float32)
    return df_m


def build_v21_anchors(df_m: pd.DataFrame, cln: pd.DataFrame):
    """Build purified V21 canonical anchors free of empty-field Earthquake, suburb Fire, and farmland Volcano."""
    cl65 = df_m["cl_k65"].to_numpy(np.int32)
    reg_ok = df_m["v7_reg_ok"].to_numpy() == 1
    low_cld = df_m["v7_cmax"].to_numpy() < 0.14
    both_clr = (cln["pre_mono"] == 0).to_numpy() & (cln["post_mono"] == 0).to_numpy()

    high_core = reg_ok & low_cld & (
        (df_m["cos_v7_r_any"] > 0.05)
        | (df_m["v7_g32_p95"] > np.quantile(df_m["v7_g32_p95"][reg_ok], 0.72))
        | (df_m["ladi_v7_d_debris_any"] > 0.05)
        | (df_m["ladi_v7_d_trees_damage"] > 0.12)
        | (df_m["ladi_v7_d_flooding_structures"] > 0.02)
    )

    c_rows = []
    for k in range(65):
        m = cl65 == k
        mc = m & high_core
        if mc.sum() < 4: mc = m & reg_ok & low_cld
        if mc.sum() < 3: mc = m
        mr = m & reg_ok
        if mr.sum() < 3: mr = m
        mr_clr = m & reg_ok & both_clr
        if mr_clr.sum() < 3: mr_clr = mr

        l_flS_q = float(np.quantile(df_m.loc[m, "ladi_v7_d_flooding_structures"], 0.85))
        l_flA_q = float(np.quantile(df_m.loc[m, "ladi_v7_d_flooding_any"], 0.85))
        l_trD_q = float(np.quantile(df_m.loc[m, "ladi_v7_d_trees_damage"], 0.85))

        c_rows.append({
            "k65": k, "n": int(m.sum()), "bldg": float(df_m.loc[mr, "cos_v7_bldg_frac"].mean()),
            "cos_hits": float((df_m.loc[mr, "cos_v7_r_any"] > 0.05).mean()),
            "r_dst": float(df_m.loc[mc, "cos_v7_r_destr"].mean()),
            "blast_rad": float(df_m.loc[mc, "v7_blast_weighted_rad"].mean()),
            "blast_true": float(df_m.loc[mc, "v20_blast_true"].mean()),
            "ind_ultra": float(df_m.loc[m, "v20_ind_ultra"].mean()),
            "bldg_van": float(df_m.loc[m, "v20_bldg_vanish"].mean()),
            "fn_postB": float(df_m.loc[m, "v4s_fn_post_building"].mean()) if "v4s_fn_post_building" in df_m.columns else 0.0,
            "char_dry": float(np.quantile(df_m.loc[mr_clr, "v7_char_dry"], 0.85)) * float(np.exp(-4.0 * max(l_flS_q, 0.0))),
            "wui_fire": float(np.quantile(df_m.loc[mr_clr, "v20_wui_fire"], 0.85)),
            "ash_true": float(np.quantile(df_m.loc[mr_clr, "v7_ash_true"], 0.85)),
            "volc_pure": float(np.quantile(df_m.loc[mr_clr, "v21_volc_pure"], 0.85)),
            "volc_ter": float(df_m.loc[m, "v20_volc_terrain"].mean()),
            "mud": float(np.quantile(df_m.loc[mr_clr, "chg_mud"], 0.85)),
            "dark_wat": float(np.quantile(df_m.loc[mr, "v7_dark_water"], 0.85)),
            "wat": float(df_m.loc[mc, "chg_water"].mean()),
            "preW": float(df_m.loc[mr, "ov_water_pre"].mean()),
            "rsc_w": float(df_m.loc[mr, "v4s_rsc_pre_water"].mean()) if "v4s_rsc_pre_water" in df_m.columns else 0.0,
            "true_coast": float(df_m.loc[mr, "v20_true_coast"].mean()),
            "sea_v2": float(df_m.loc[m, "v20_sea_v2"].mean()),
            "sub_flood": float(df_m.loc[m, "v7_suburb_flood"].mean()),
            "sub_clean": float(df_m.loc[m, "v20_sub_clean"].mean()),
            "nWat": float(df_m.loc[mc, "chg_near_water"].mean()),
            "dExG": float(df_m.loc[mc, "chg_d_exg"].mean()),
            "dGrd": float(df_m.loc[mc, "chg_d_grad"].mean()),
            "l_trD": l_trD_q, "l_flS": l_flS_q, "l_flA": l_flA_q,
            "l_deb": float(np.quantile(df_m.loc[m, "ladi_v7_d_debris_any"], 0.85)),
            "l_bldg_min": float(df_m.loc[m, "ladi_v7_post_buildings_minor_or_greater"].mean()),
            "r45_res": float(df_m.loc[m, "r45_v7_pre_dense_residential"].mean()),
            "r45_for": float(df_m.loc[m, "r45_v7_pre_forest"].mean() + df_m.loc[m, "r45_v7_pre_chaparral"].mean()),
            "meadow_tr": float(df_m.loc[m, "v20_meadow_trees"].mean()),
            "farm_mix": float(df_m.loc[m, "v20_farm_mix"].mean()),
            "v4_flb": float(df_m.loc[m, "v4s_fld_d_building_flooded"].mean()) if "v4s_fld_d_building_flooded" in df_m.columns else 0.0,
            "v4_wat": float(df_m.loc[m, "v4s_fn_d_water"].mean()) if "v4s_fn_d_water" in df_m.columns else 0.0,
        })
    cdf = pd.DataFrame(c_rows)
    zc = lambda c: (cdf[c].to_numpy(np.float32) - cdf[c].mean()) / max(cdf[c].std(), 1e-5)

    wui_idx = 0.85 * zc("wui_fire") + 0.70 * zc("bldg_van") + 0.45 * zc("char_dry") + 0.35 * zc("l_trD") - 0.30 * zc("dExG")
    flood_idx = 0.70 * zc("sub_flood") + 0.65 * zc("l_flS") + 0.50 * zc("l_flA") + 0.40 * zc("v4_flb") + 0.35 * zc("dark_wat")

    sc_df = pd.DataFrame({"k65": cdf["k65"], "n": cdf["n"]})
    sc_df["Earthquake"] = (
        1.55 * zc("bldg") + 1.50 * zc("r45_res") + 0.75 * zc("r_dst") + 0.65 * zc("l_deb") + 0.35 * zc("dGrd") + 0.35 * zc("cos_hits")
        - 1.25 * np.maximum(wui_idx, 0) - 0.80 * np.maximum(flood_idx, 0) - 0.85 * np.maximum(zc("true_coast"), 0)
        - 0.85 * np.maximum(zc("blast_true"), 0) - 0.55 * np.maximum(zc("volc_pure"), 0)
    )
    sc_df["Fire"] = (
        1.20 * zc("wui_fire") + 1.05 * zc("char_dry") + 0.90 * zc("bldg_van") + 1.05 * zc("r45_for") - 0.50 * zc("dExG") + 0.45 * zc("l_trD")
        + 0.35 * np.maximum(zc("r_dst"), 0) * (zc("wui_fire") > -0.1)
        - 1.05 * np.maximum(flood_idx, 0) - 1.15 * np.maximum(zc("sub_clean"), 0) - 0.95 * np.maximum(zc("true_coast"), 0)
        - 0.75 * np.maximum(zc("volc_pure"), 0) - 0.55 * np.maximum(zc("farm_mix"), 0) - 0.50 * np.maximum(zc("bldg") - 0.8, 0)
    )
    sc_df["Hurricane"] = (
        1.35 * zc("sub_flood") + 1.15 * zc("l_flS") + 1.05 * zc("sub_clean") + 0.80 * zc("l_flA") + 0.65 * zc("l_trD") + 0.55 * zc("v4_flb") + 0.45 * zc("dark_wat") + 0.25 * zc("farm_mix")
        - 1.05 * np.maximum(zc("true_coast"), 0) - 0.65 * np.maximum(zc("volc_pure"), 0) - 0.60 * np.maximum(zc("blast_true"), 0)
    )
    sc_df["Tsunami"] = (
        1.95 * zc("true_coast") + 1.45 * zc("sea_v2") + 0.90 * zc("rsc_w") + 0.85 * zc("preW") + 0.55 * zc("wat") + 0.55 * zc("nWat") + 0.45 * zc("v4_wat")
        - 0.85 * np.maximum(zc("sub_clean"), 0) - 0.55 * np.maximum(zc("farm_mix"), 0) - 0.55 * np.maximum(zc("volc_pure"), 0) - 0.45 * np.maximum(zc("r45_for"), 0)
    )
    sc_df["Volcano"] = (
        2.35 * zc("volc_pure") + 1.15 * zc("volc_ter") + 0.75 * zc("ash_true") + 0.25 * zc("mud") - 0.45 * zc("dGrd")
        - 1.35 * zc("meadow_tr") - 1.75 * np.maximum(zc("farm_mix"), 0) - 0.95 * np.maximum(zc("bldg"), 0)
        - 0.85 * np.maximum(flood_idx, 0) - 0.75 * np.maximum(zc("true_coast"), 0) - 0.85 * np.maximum(zc("char_dry"), 0) - 0.45 * np.maximum(zc("l_deb"), 0)
    )
    sc_df["Explosion"] = (
        1.75 * zc("blast_true") + 1.25 * zc("ind_ultra") + 0.85 * zc("blast_rad") + 0.50 * zc("fn_postB") + 0.40 * zc("l_bldg_min") + 0.30 * zc("cos_hits")
        - 1.55 * np.maximum(wui_idx, 0) - 1.15 * np.maximum(zc("bldg_van"), 0) - 1.45 * np.maximum(zc("r45_res"), 0)
        - 2.10 * np.maximum(zc("true_coast"), 0) - 0.85 * np.maximum(zc("sub_clean"), 0) - 0.70 * np.maximum(flood_idx, 0) - 0.45 * np.maximum(zc("volc_pure"), 0)
    )

    sc_arr = sc_df[CLS_LIST].to_numpy()
    s_sorted = np.sort(sc_arr, axis=1)
    margin_k = s_sorted[:, -1] - s_sorted[:, -2]
    pred_k = sc_arr.argmax(axis=1)
    top_sc = sc_arr.max(axis=1)
    ex = np.exp((sc_arr - sc_arr.max(1, keepdims=True)) / 0.80)
    k_probs = ex / ex.sum(1, keepdims=True)

    anchor_k = np.zeros(65, dtype=bool)
    cap_map = {0: 360, 1: 310, 2: 330, 3: 240, 4: 240, 5: 190}
    for c in range(6):
        c_ks = sorted(
            [
                k for k in range(65)
                if pred_k[k] == c and margin_k[k] >= 0.70 and top_sc[k] >= 0.30 and (c != 0 or cdf.loc[k, "bldg"] >= 0.16)
            ],
            key=lambda kk: -top_sc[kk] - 0.5 * margin_k[kk],
        )
        tot = 0
        for kk in c_ks:
            if tot >= cap_map[c]:
                break
            anchor_k[kk] = True
            tot += int(cdf.loc[kk, "n"])
    return k_probs[cl65], margin_k[cl65], anchor_k[cl65], sc_df, cdf


def main() -> None:
    t_start = time.time()
    seed_everything(SEED)
    df_m = pl.read_parquet(ARTIFACTS_DIR / "features_v7_master.parquet").to_pandas()
    cln = pl.read_parquet(V7_DIR / "clean_stats_v7.parquet").to_pandas()
    reg = pl.read_parquet(V7_DIR / "reg_v7_aligned.parquet").to_pandas()
    man = np.load(ARTIFACTS_DIR / "v7_clean_manifold.npz", allow_pickle=True)
    s_npz = np.load(V7_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
    v_npz = np.load(V7_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)
    l_npz = np.load(V7_DIR / "ladi_v2_embs_v7.npz", allow_pickle=True)
    c_npz = np.load(V7_DIR / "xview2_changeos_embs_v7.npz", allow_pickle=True)

    df_m = add_v21_physics_cols(df_m)
    ids = df_m["Id"].astype(str).to_numpy()
    folds = df_m["fold"].to_numpy(np.int32)
    N = len(ids)

    P_va_soft, margin_a, anchor_m, sc_df, cdf = build_v21_anchors(df_m, cln)
    y_va = P_va_soft.argmax(axis=1)
    print(f"[STAGE 0 V21] Canonical anchors: {anchor_m.sum()}/3180")
    print("  V21 anchor sizes:", {CLS_LIST[c]: int((y_va[anchor_m] == c).sum()) for c in range(6)})
    for c_i, cname in enumerate(CLS_LIST):
        ks = [k for k in range(65) if bool(anchor_m[df_m["cl_k65"].to_numpy() == k][0]) and sc_df.loc[k, CLS_LIST].to_numpy().argmax() == c_i]
        desc = ", ".join(f"s{k}(n={int(cdf.iloc[k]['n'])})" for k in ks)
        print(f"    {cname:10s}: {desc}")

    X_view_b_raw = np.hstack([
        0.35 * l2n(s_npz["rot_g0"].astype(np.float32) + s_npz["rot_g1"].astype(np.float32)),
        0.25 * l2n(v_npz["vb_rot_g0"].astype(np.float32) + v_npz["vb_rot_g1"].astype(np.float32)),
        0.20 * l2n(v_npz["cx_g0"].astype(np.float32) + v_npz["cx_g1"].astype(np.float32)),
        0.15 * l2n(s_npz["gry_pre"].astype(np.float32) + s_npz["gry_post"].astype(np.float32)),
        0.20 * l2n(s_npz["gry_topchg"].astype(np.float32)),
        0.15 * l2n(s_npz["rgb_topchg"].astype(np.float32)),
        0.15 * l2n(c_npz["dec_dmg"].astype(np.float32)),
        0.10 * l2n(c_npz["dec_all"].astype(np.float32)),
    ]).astype(np.float32)

    drop_cols = {"Id", "fold", "cl_k30", "cl_k55", "cl_k65", "v7_reg_ok", "v7_cmax", "v7_vis_w"}
    view_a_cols = [c for c in df_m.columns if c not in drop_cols and not c.startswith(("v7_sat", "v7_vitb", "v7_cnx"))]
    X_view_a_tab = df_m[view_a_cols].to_numpy(np.float32)
    X_lad_r45 = np.hstack([
        l2n(l_npz["ladi_pre"].astype(np.float32)), l2n(l_npz["ladi_post"].astype(np.float32)), 0.7 * l2n(l_npz["ladi_diff"].astype(np.float32)),
        l2n(v_npz["r45_e0"].astype(np.float32)), l2n(v_npz["r45_e1"].astype(np.float32)),
    ]).astype(np.float32)

    T_site = build_site_transition(man, n=N)

    # Round 1 Strictly Zero-Overlap Cross-View OOF
    oof_b_r1 = np.zeros((N, 6), dtype=np.float32)
    oof_a_r1 = np.zeros((N, 6), dtype=np.float32)
    for f in range(5):
        tr = (folds != f) & anchor_m
        va = folds == f
        cw_r1 = compute_sample_class_weights(y_va[tr], np.ones(tr.sum(), dtype=np.float32), power=0.58)

        pca_b = PCA(n_components=96, random_state=SEED)
        Xb_tr = pca_b.fit_transform(X_view_b_raw[tr])
        Xb_va = pca_b.transform(X_view_b_raw[va])
        sc_b = StandardScaler()
        Xb_tr_s = sc_b.fit_transform(Xb_tr)
        Xb_va_s = sc_b.transform(Xb_va)

        lr_b = LogisticRegression(C=0.40, max_iter=1000, class_weight=cw_r1, random_state=SEED)
        lr_b.fit(Xb_tr_s, y_va[tr])
        p_b_mlp, _ = train_resmlp_fold(Xb_tr_s, P_va_soft[tr], np.ones(tr.sum(), dtype=np.float32), Xb_va_s, seed=SEED + f, epochs=60)
        oof_b_r1[va] = 0.50 * lr_b.predict_proba(Xb_va_s) + 0.50 * p_b_mlp

        pca_lr = PCA(n_components=48, random_state=SEED)
        Xa_tr = np.hstack([X_view_a_tab[tr], pca_lr.fit_transform(X_lad_r45[tr])])
        Xa_va = np.hstack([X_view_a_tab[va], pca_lr.transform(X_lad_r45[va])])
        sw_a = np.array([cw_r1[c] for c in y_va[tr]], dtype=np.float32)
        lgb_a = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.04, num_leaves=15, subsample=0.8, colsample_bytree=0.5, min_child_samples=20, random_state=SEED + f, verbose=-1, n_jobs=8)
        lgb_a.fit(Xa_tr, y_va[tr], sample_weight=sw_a)
        oof_a_r1[va] = lgb_a.predict_proba(Xa_va)

    print(f"[ROUND 1 ZERO-OVERLAP OOF] ViewB(DINO) F1={f1_score(y_va[anchor_m], oof_b_r1[anchor_m].argmax(1), average='macro'):.4f} | ViewA(LGB) F1={f1_score(y_va[anchor_m], oof_a_r1[anchor_m].argmax(1), average='macro'):.4f}")

    p_b_sm = smooth_probs(oof_b_r1, T_site, gamma=0.35, steps=1)
    p_a_sm = smooth_probs(oof_a_r1, T_site, gamma=0.30, steps=1)
    p_cons = np.sqrt(np.clip(p_b_sm * p_a_sm, 1e-8, 1.0))
    p_cons /= p_cons.sum(1, keepdims=True)

    agree_non_anchor = (~anchor_m) & (p_b_sm.argmax(1) == p_a_sm.argmax(1)) & (p_cons.max(1) >= 0.42)
    r2_mask = anchor_m | agree_non_anchor
    y_r2 = np.where(anchor_m, y_va, p_cons.argmax(1))
    P_r2_soft = np.where(anchor_m[:, None], 0.72 * P_va_soft + 0.28 * p_cons, p_cons)
    w_r2 = np.where(anchor_m, 1.0, np.clip(p_cons.max(1), 0.40, 0.90)).astype(np.float32)
    print(f"[ROUND 2 EXPANDED] Pool={r2_mask.sum()}/3180 (+{agree_non_anchor.sum()} non-anchors) | dist={ {CLS_LIST[c]: int((y_r2[r2_mask]==c).sum()) for c in range(6)} }")

    meta = {"view_a_cols": view_a_cols, "cls_list": CLS_LIST, "gamma": 0.35, "steps": 1}
    (V21_MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(V21_MODEL_DIR / "transition_site_top16.npz", indices=T_site.indices, indptr=T_site.indptr, data=T_site.data, shape=np.array(T_site.shape))

    oof_models = {nm: np.zeros((N, 6), dtype=np.float32) for nm in ["M1_DINO_LogReg", "M2_Joint_ResMLP", "M3_LGBM_Leaf", "M4_LGBM_ET", "M5_XGB_Hist", "M6_CatBoost"]}
    for f in range(5):
        tr = (folds != f) & r2_mask
        va = folds == f
        cw_dict = compute_sample_class_weights(y_r2[tr], w_r2[tr], power=0.58)

        pca_b = PCA(n_components=96, random_state=SEED)
        Xb_tr = pca_b.fit_transform(X_view_b_raw[tr])
        Xb_va = pca_b.transform(X_view_b_raw[va])

        pca_lr = PCA(n_components=48, random_state=SEED)
        Xlr_tr = pca_lr.fit_transform(X_lad_r45[tr])
        Xlr_va = pca_lr.transform(X_lad_r45[va])

        sc_b = StandardScaler()
        Xb_tr_s = sc_b.fit_transform(Xb_tr)
        Xb_va_s = sc_b.transform(Xb_va)

        m1 = LogisticRegression(C=0.45, max_iter=1000, class_weight=cw_dict, random_state=SEED)
        m1.fit(Xb_tr_s, y_r2[tr], sample_weight=w_r2[tr])
        oof_models["M1_DINO_LogReg"][va] = m1.predict_proba(Xb_va_s)

        Xj_tr_raw = np.hstack([Xb_tr, Xlr_tr, X_view_a_tab[tr]])
        Xj_va_raw = np.hstack([Xb_va, Xlr_va, X_view_a_tab[va]])
        sc_j = StandardScaler()
        Xj_tr_s = np.clip(sc_j.fit_transform(Xj_tr_raw), -6.0, 6.0)
        Xj_va_s = np.clip(sc_j.transform(Xj_va_raw), -6.0, 6.0)

        np.savez_compressed(
            V21_MODEL_DIR / f"transforms_fold{f}.npz",
            pca_b_mean=pca_b.mean_.astype(np.float32), pca_b_comp=pca_b.components_.astype(np.float32),
            pca_lr_mean=pca_lr.mean_.astype(np.float32), pca_lr_comp=pca_lr.components_.astype(np.float32),
            sc_b_mean=sc_b.mean_.astype(np.float32), sc_b_scale=sc_b.scale_.astype(np.float32),
            m1_coef=m1.coef_.astype(np.float32), m1_int=m1.intercept_.astype(np.float32),
            sc_j_mean=sc_j.mean_.astype(np.float32), sc_j_scale=sc_j.scale_.astype(np.float32),
        )

        p_m2, st_m2 = train_resmlp_fold(Xj_tr_s, P_r2_soft[tr], w_r2[tr], Xj_va_s, seed=SEED + f, epochs=65)
        oof_models["M2_Joint_ResMLP"][va] = p_m2
        torch.save(st_m2, V21_MODEL_DIR / f"m2_resmlp_fold{f}.pt")

        sw_tr = w_r2[tr] * np.array([cw_dict[c] for c in y_r2[tr]], dtype=np.float32)

        m3 = lgb.LGBMClassifier(n_estimators=280, learning_rate=0.035, num_leaves=15, subsample=0.80, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.0, min_child_samples=20, random_state=SEED + f, verbose=-1, n_jobs=8)
        m3.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M3_LGBM_Leaf"][va] = m3.predict_proba(Xj_va_raw)
        m3.booster_.save_model(str(V21_MODEL_DIR / f"m3_lgb_leaf_fold{f}.txt"))

        m4 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.035, num_leaves=19, extra_trees=True, subsample=0.80, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.5, min_child_samples=20, random_state=SEED + 100 + f, verbose=-1, n_jobs=8)
        m4.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M4_LGBM_ET"][va] = m4.predict_proba(Xj_va_raw)
        m4.booster_.save_model(str(V21_MODEL_DIR / f"m4_lgb_et_fold{f}.txt"))

        m5 = xgb.XGBClassifier(n_estimators=260, learning_rate=0.035, max_depth=4, tree_method="hist", max_bin=128, subsample=0.80, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.5, random_state=SEED + f, eval_metric="mlogloss", n_jobs=8)
        m5.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M5_XGB_Hist"][va] = m5.predict_proba(Xj_va_raw)
        m5.save_model(str(V21_MODEL_DIR / f"m5_xgb_fold{f}.json"))

        m6 = CatBoostClassifier(iterations=320, learning_rate=0.05, depth=5, border_count=64, rsm=0.45, l2_leaf_reg=6.0, random_seed=SEED + f, verbose=0, thread_count=8)
        m6.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M6_CatBoost"][va] = m6.predict_proba(Xj_va_raw)
        m6.save_model(str(V21_MODEL_DIR / f"m6_cat_fold{f}.cbm"))

    print(f"\n=== ROUND 2 V21 OOF SCORES (trained in {time.time()-t_start:.1f}s) ===")
    for nm, P in oof_models.items():
        f1_r2 = f1_score(y_r2[r2_mask], P[r2_mask].argmax(1), average="macro")
        f1_anch = f1_score(y_va[anchor_m], P[anchor_m].argmax(1), average="macro")
        ll_anch = log_loss(y_va[anchor_m], np.clip(P[anchor_m], 1e-6, 1.0))
        fold_f1s = [f1_score(y_va[(folds==f)&anchor_m], P[(folds==f)&anchor_m].argmax(1), average="macro") for f in range(5)]
        np.save(OOF_DIR / f"oof_v21_{nm}.npy", P)
        print(f"  {nm:16s} | AnchorF1={f1_anch:.4f} (std={np.std(fold_f1s):.4f}) | R2PoolF1={f1_r2:.4f} | AnchorLL={ll_anch:.4f}")

    m_names = list(oof_models.keys())
    X_meta = np.hstack([np.log(np.clip(oof_models[nm], 1e-5, 1.0)) for nm in m_names]).astype(np.float32)
    P_meta = np.zeros((N, 6), dtype=np.float32)
    meta_coefs, meta_ints = [], []
    for f in range(5):
        tr = (folds != f) & r2_mask
        va = folds == f
        cw_meta = compute_sample_class_weights(y_r2[tr], w_r2[tr], power=0.58)
        mc = LogisticRegression(C=0.25, max_iter=1000, class_weight=cw_meta, random_state=SEED)
        mc.fit(X_meta[tr], y_r2[tr], sample_weight=w_r2[tr])
        P_meta[va] = mc.predict_proba(X_meta[va])
        meta_coefs.append(mc.coef_.astype(np.float32))
        meta_ints.append(mc.intercept_.astype(np.float32))

    W_ens = {"M1_DINO_LogReg": 0.14, "M2_Joint_ResMLP": 0.22, "M3_LGBM_Leaf": 0.16, "M4_LGBM_ET": 0.16, "M5_XGB_Hist": 0.16, "M6_CatBoost": 0.16}
    P_blend = sum(w * oof_models[nm] for nm, w in W_ens.items())
    P_blend /= P_blend.sum(axis=1, keepdims=True)
    P_ens_raw = 0.50 * P_blend + 0.50 * P_meta
    P_ens_raw /= P_ens_raw.sum(axis=1, keepdims=True)

    np.savez_compressed(
        V21_MODEL_DIR / "ensemble_config.npz",
        m_names=np.array(m_names),
        w_ens=np.array([W_ens[nm] for nm in m_names], dtype=np.float32),
        meta_coefs=np.stack(meta_coefs),
        meta_ints=np.stack(meta_ints),
    )

    fold_hyb = [f1_score(y_va[(folds==f)&anchor_m], P_ens_raw[(folds==f)&anchor_m].argmax(1), average="macro") for f in range(5)]
    print(f"\n[ENSEMBLE RAW] Blend={f1_score(y_va[anchor_m], P_blend[anchor_m].argmax(1), average='macro'):.4f} | Meta={f1_score(y_va[anchor_m], P_meta[anchor_m].argmax(1), average='macro'):.4f} | Hybrid={f1_score(y_va[anchor_m], P_ens_raw[anchor_m].argmax(1), average='macro'):.4f} ± {np.std(fold_hyb):.4f}")

    for gam, stp in [(0.0, 0), (0.30, 1), (0.35, 1), (0.45, 1)]:
        P_s = P_ens_raw if stp == 0 else smooth_probs(P_ens_raw, T_site, gamma=gam, steps=stp)
        pred_s = P_s.argmax(1)
        f1_a = f1_score(y_va[anchor_m], pred_s[anchor_m], average="macro")
        f1_d = f1_score(pred_s[anchor_m], oof_models["M1_DINO_LogReg"][anchor_m].argmax(1), average="macro")
        dist = {CLS_LIST[c]: int((pred_s == c).sum()) for c in range(6)}
        print(f"  gamma={gam:.2f}, steps={stp} | AnchorF1={f1_a:.4f} | DisjDINO={f1_d:.4f} | {dist}")

    P_champ = smooth_probs(P_ens_raw, T_site, gamma=0.35, steps=1)
    np.save(OOF_DIR / "oof_v21_blend_raw.npy", P_ens_raw)
    np.save(OOF_DIR / "oof_v21_champ_diffused.npy", P_champ)

    sub_champ = pd.DataFrame({"Id": ids, "Phenomenon": [CLS_LIST[i] for i in P_champ.argmax(1)]})
    sub_hedge = pd.DataFrame({"Id": ids, "Phenomenon": [CLS_LIST[i] for i in P_ens_raw.argmax(1)]})
    sub_champ.to_csv(PREDS_DIR / "sub_v21b_v7champ_diffused.csv", index=False)
    sub_hedge.to_csv(PREDS_DIR / "sub_v21a_v7champ_raw.csv", index=False)

    sample_sub = pd.read_csv(ROOT_DIR / "task_2" / "data" / "sample_submission.csv")
    for sname, sdf in [("sub_v21a", sub_hedge), ("sub_v21b", sub_champ)]:
        assert len(sdf) == len(sample_sub), f"{sname}: row mismatch"
        assert list(sdf.columns) == list(sample_sub.columns), f"{sname}: col mismatch"
        assert (sdf.iloc[:, 0].values == sample_sub.iloc[:, 0].values).all(), f"{sname}: ID mismatch"
        assert not sdf.isna().any().any(), f"{sname}: NaN"

    pred_c = P_champ.argmax(1)
    cl65 = df_m["cl_k65"].to_numpy()
    print("\n=== V21 FULL KEY-SITE BREAKDOWN ===")
    for cid in [2, 3, 6, 7, 9, 10, 11, 13, 16, 20, 22, 23, 24, 26, 28, 30, 31, 33, 34, 35, 36, 37, 38, 40, 41, 43, 45, 46, 47, 48, 50, 53, 55, 57, 59, 60, 62, 63]:
        m = cl65 == cid
        vc = pd.Series([CLS_LIST[pred_c[i]] for i in np.where(m)[0]]).value_counts().to_dict()
        vc_str = " ".join(f"{c[:2]}:{vc.get(c,0)}" for c in CLS_LIST if vc.get(c, 0) > 0)
        print(f"  s{cid:02d}(n={m.sum():2d}, bld={df_m.loc[m, 'cos_v7_bldg_frac'].mean():.2f}) -> {vc_str}")

    one_f = pd.get_dummies(pred_c).to_numpy(np.float32)
    print("\n=== CONFOUNDER AUDIT V21 ===")
    for c_nm in ["pre_cld", "post_cld", "pre_mono", "post_mono"]:
        yv = cln[c_nm].to_numpy(np.float32)
        mr = Ridge(alpha=5.0).fit(one_f, yv)
        r2 = max(0.0, 1.0 - float(np.mean((yv - mr.predict(one_f)) ** 2)) / (float(np.var(yv)) + 1e-8))
        print(f"  Confounder R2({c_nm:9s}) = {r2:.4f}")

    render_class_sheets(ids, pred_c, P_champ, reg, SHEET_DIR)


if __name__ == "__main__":
    main()
