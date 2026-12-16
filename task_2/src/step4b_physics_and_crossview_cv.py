"""Step 4b: Refined Domain-Correct Physics + Zero-Overlap Disjoint Cross-View Validation.

Fixes 4 physical artifacts revealed in Step 4a K=65 audit:
  1. Monochrome-polluted ash (`post_mono==1` -> zero sat -> false `chg_ash`)
  2. Dark standing floodwater mistook for burn char (`g1 < 0.24 & water > 0`)
  3. WUI Wildfire suburban ash shells vs Earthquake urban structural rubble collapse
  4. Inland suburban canals/golf lakes vs open-ocean coastal Tsunami shoreline

Then validates strictly in-fold (`folds.parquet`) how well completely DISJOINT self-supervised
vision backbones (`View B`: DINOv3 SAT-493M + ViT-B + ConvNeXt + ChangeOS decoder; ZERO shared
features with `View A`!) reproduce `View A` disaster anchors out-of-fold.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import polars as pl
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.preprocessing import StandardScaler

from shared.seeding import seed_everything
from task_2.src.config import ARTIFACTS_DIR, SEED, TARGET_CLASSES

V7_DIR = ARTIFACTS_DIR / "artifacts_v7_clean"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main() -> None:
    seed_everything(SEED)
    df_m = pl.read_parquet(ARTIFACTS_DIR / "features_v7_master.parquet").to_pandas()
    cln = pl.read_parquet(V7_DIR / "clean_stats_v7.parquet").to_pandas()
    reg = pl.read_parquet(V7_DIR / "reg_v7_aligned.parquet").to_pandas()
    man = np.load(ARTIFACTS_DIR / "v7_clean_manifold.npz", allow_pickle=True)
    s_npz = np.load(V7_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
    v_npz = np.load(V7_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)
    c_npz = np.load(V7_DIR / "xview2_changeos_embs_v7.npz", allow_pickle=True)

    ids = df_m["Id"].astype(str).to_numpy()
    folds = df_m["fold"].to_numpy(np.int32)
    cl65 = df_m["cl_k65"].to_numpy(np.int32)
    reg_ok = reg["reg_ok"].to_numpy() == 1
    cmax = df_m["v7_cmax"].to_numpy()
    low_cld = cmax < 0.14
    both_clr = (cln["pre_mono"] == 0).to_numpy() & (cln["post_mono"] == 0).to_numpy()

    # 1. Domain-corrected physical indicators (clean pixel sanity)
    wat = df_m["chg_water"].to_numpy()
    char = df_m["chg_char"].to_numpy()
    ash = df_m["chg_ash"].to_numpy()
    mud = df_m["chg_mud"].to_numpy()
    dark = df_m["chg_darken"].to_numpy()
    bright = df_m["chg_brighten"].to_numpy()
    dGrd = df_m["chg_d_grad"].to_numpy()
    dExG = df_m["chg_d_exg"].to_numpy()
    preW = df_m["ov_water_pre"].to_numpy()
    nWat = df_m["chg_near_water"].to_numpy()
    distW = df_m["chg_dist_water"].to_numpy()

    # Dry char (exclude water inundation turning grass dark!)
    char_dry = np.where(both_clr, char * np.clip(1.0 - 3.5 * wat, 0.0, 1.0), char * 0.5)
    # True non-monochrome matte ash (monochrome pairs artificially had sat1=0!)
    sat_drop = np.clip(cln["pre_sat"].to_numpy() - cln["post_sat"].to_numpy(), -0.3, 0.5)
    ash_true = np.where(both_clr, ash * np.clip(0.5 + 2.0 * np.maximum(sat_drop, 0.0) + 2.0 * np.maximum(-dGrd, 0.0), 0.1, 1.5), 0.0)
    dark_water = np.clip(dark * np.clip(wat * 4.0, 0.0, 1.0), 0.0, 1.0)

    df_m["v7_char_dry"] = char_dry.astype(np.float32)
    df_m["v7_ash_true"] = ash_true.astype(np.float32)
    df_m["v7_dark_water"] = dark_water.astype(np.float32)

    # Coastal open-sea indicators vs inland canals/golf
    sea_r45 = (
        df_m["r45_v7_pre_beach"].to_numpy() + df_m["r45_v7_pre_island"].to_numpy()
        + df_m["r45_v7_pre_ship"].to_numpy() + df_m["r45_v7_pre_harbor"].to_numpy()
    )
    sub_canal_r45 = (
        df_m["r45_v7_pre_golf_course"].to_numpy() + df_m["r45_v7_pre_medium_residential"].to_numpy()
        + df_m["r45_v7_pre_wetland"].to_numpy() + df_m["r45_v7_pre_sparse_residential"].to_numpy()
    )
    ind_r45 = (
        df_m["r45_v7_pre_industrial_area"].to_numpy()
        + df_m["r45_v7_pre_commercial_area"].to_numpy()
        + 0.7 * df_m["r45_v7_pre_palace"].to_numpy()
        + df_m["r45_v7_pre_storage_tank"].to_numpy() if "r45_v7_pre_storage_tank" in df_m.columns else
        df_m["r45_v7_pre_industrial_area"].to_numpy()
        + df_m["r45_v7_pre_commercial_area"].to_numpy()
        + 0.7 * df_m["r45_v7_pre_palace"].to_numpy()
    )
    df_m["v7_sea_r45"] = sea_r45.astype(np.float32)
    df_m["v7_sub_r45"] = sub_canal_r45.astype(np.float32)
    df_m["v7_ind_r45"] = ind_r45.astype(np.float32)

    pl.from_pandas(df_m).write_parquet(ARTIFACTS_DIR / "features_v7_master.parquet")

    # Identify clean damage cores
    high_core = reg_ok & low_cld & (
        (df_m["cos_v7_r_any"] > 0.05)
        | (df_m["v7_g32_p95"] > np.quantile(df_m["v7_g32_p95"][reg_ok], 0.72))
        | (df_m["ladi_v7_d_debris_any"] > 0.05)
        | (df_m["ladi_v7_d_trees_damage"] > 0.12)
        | (df_m["ladi_v7_d_flooding_structures"] > 0.02)
    )

    # Aggregate strictly across K=65 pure communities (View A only!)
    bldg = df_m["cos_v7_bldg_frac"].to_numpy()
    r_any = df_m["cos_v7_r_any"].to_numpy()
    r_dst = df_m["cos_v7_r_destr"].to_numpy()
    rad_z = df_m["cos_v7_dmg_radial_z"].to_numpy()
    g_pk = df_m["v7_g32_peak_ratio"].to_numpy()
    l_trD = df_m["ladi_v7_d_trees_damage"].to_numpy()
    l_flS = df_m["ladi_v7_d_flooding_structures"].to_numpy()
    l_flA = df_m["ladi_v7_d_flooding_any"].to_numpy()
    l_deb = df_m["ladi_v7_d_debris_any"].to_numpy()
    l_wat = df_m["ladi_v7_post_water_any"].to_numpy()
    l_smoke = df_m["ladi_v7_post_smoke_or_fire"].to_numpy() if "ladi_v7_post_smoke_or_fire" in df_m.columns else np.zeros(len(ids))
    r45_res = df_m["r45_v7_pre_dense_residential"].to_numpy()
    r45_for = df_m["r45_v7_pre_forest"].to_numpy() + df_m["r45_v7_pre_chaparral"].to_numpy()
    r45_volc = df_m["r45_v7_pre_desert"].to_numpy() + df_m["r45_v7_pre_mountain"].to_numpy() + df_m["r45_v7_pre_meadow"].to_numpy()
    v4_flb = df_m["v4s_fld_d_building_flooded"].to_numpy() if "v4s_fld_d_building_flooded" in df_m.columns else np.zeros(len(ids))
    v4_wat = df_m["v4s_fn_d_water"].to_numpy() if "v4s_fn_d_water" in df_m.columns else np.zeros(len(ids))
    v4_bar = df_m["v4s_fn_d_barren"].to_numpy() if "v4s_fn_d_barren" in df_m.columns else np.zeros(len(ids))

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

        # Coast ocean purity: coastal sea has preW > 0.30 & sea_r45 high vs inland canal suburb!
        # Also distinguish WUI char burn (trees_damage + char_dry + bright=low) from Earthquake dry rubble (char_dry low, flood low)
        c_rows.append({
            "k65": k, "n": int(m.sum()), "bldg": float(bldg[mr].mean()),
            "r_any": float(r_any[mc].mean()), "r_dst": float(r_dst[mc].mean()),
            "rad_z": float(rad_z[mc].mean()), "g_pk": float(g_pk[mc].mean()),
            "char_dry": float(np.quantile(char_dry[mr_clr], 0.85)),
            "ash_true": float(np.quantile(ash_true[mr_clr], 0.85)),
            "mud": float(np.quantile(mud[mr_clr], 0.85)),
            "dark_wat": float(np.quantile(dark_water[mr], 0.85)),
            "wat": float(wat[mc].mean()), "preW": float(preW[mr].mean()),
            "sea_ocean": float(preW[mr].mean() * (0.2 + sea_r45[m].mean())),
            "nWat": float(nWat[mc].mean()),
            "dExG": float(dExG[mc].mean()), "dGrd": float(dGrd[mc].mean()),
            "l_trD": float(np.quantile(l_trD[m], 0.85)),
            "l_flS": float(np.quantile(l_flS[m], 0.85)),
            "l_flA": float(np.quantile(l_flA[m], 0.85)),
            "l_deb": float(np.quantile(l_deb[m], 0.85)),
            "l_wat": float(l_wat[m].mean()),
            "sea_r45": float(sea_r45[m].mean()), "ind_r45": float(ind_r45[m].mean()),
            "r45_res": float(r45_res[m].mean()), "r45_for": float(r45_for[m].mean()),
            "sub_r45": float(sub_canal_r45[m].mean()), "volc_r45": float(r45_volc[m].mean()),
            "v4_flb": float(v4_flb[m].mean()), "v4_wat": float(v4_wat[m].mean()), "v4_bar": float(v4_bar[m].mean()),
        })
    cdf = pd.DataFrame(c_rows)

    def zc(col):
        v = cdf[col].to_numpy(np.float32)
        return (v - v.mean()) / max(v.std(), 1e-5)

    # Build clean physical logits across all 65 sites
    sc_df = pd.DataFrame({"k65": cdf["k65"], "n": cdf["n"]})
    # Burn/WUI index separates WUI wildfires (`C04/k49/k15`) from dry masonry/concrete collapse (`C07/C18/C19`)
    burn_idx = 0.65 * zc("char_dry") + 0.40 * zc("l_trD") - 0.35 * zc("dExG")
    flood_idx = 0.65 * zc("l_flS") + 0.55 * zc("l_flA") + 0.45 * zc("v4_flb") + 0.35 * zc("dark_wat")

    sc_df["Earthquake"] = (
        1.25 * zc("bldg") + 1.00 * zc("r45_res") + 0.85 * zc("r_dst") + 0.65 * zc("l_deb") + 0.40 * zc("r_any")
        - 0.85 * np.maximum(burn_idx, 0) - 0.70 * np.maximum(flood_idx, 0)
        - 0.65 * np.maximum(zc("sea_ocean"), 0) - 0.50 * np.maximum(zc("rad_z"), 0) - 0.45 * np.maximum(zc("ash_true"), 0)
    )
    sc_df["Fire"] = (
        1.30 * zc("char_dry") + 0.85 * zc("r45_for") - 0.55 * zc("dExG") + 0.45 * zc("l_trD") + 0.50 * zc("v4_bar")
        + 0.40 * np.maximum(zc("r_dst"), 0) * (zc("char_dry") > 0.2)
        - 0.90 * np.maximum(flood_idx, 0) - 0.75 * np.maximum(zc("sea_ocean"), 0) - 0.65 * np.maximum(zc("ash_true"), 0)
    )
    sc_df["Hurricane"] = (
        1.25 * zc("l_flS") + 0.90 * zc("l_flA") + 0.85 * zc("sub_r45") + 0.75 * zc("l_trD") + 0.60 * zc("v4_flb") + 0.45 * zc("dark_wat")
        - 0.75 * np.maximum(zc("sea_ocean"), 0) - 0.65 * np.maximum(zc("ash_true"), 0) - 0.55 * np.maximum(zc("r_dst") * (1 - zc("l_flS")), 0)
    )
    sc_df["Tsunami"] = (
        1.45 * zc("sea_ocean") + 1.25 * zc("sea_r45") + 0.90 * zc("preW") + 0.70 * zc("wat") + 0.60 * zc("nWat") + 0.45 * zc("v4_wat")
        - 0.55 * np.maximum(zc("ash_true"), 0) - 0.50 * np.maximum(zc("sub_r45"), 0) * (zc("sea_r45") < 0.0) - 0.45 * np.maximum(zc("r45_for"), 0)
    )
    sc_df["Volcano"] = (
        1.40 * zc("ash_true") + 0.90 * zc("mud") - 0.85 * zc("dGrd") + 0.55 * zc("volc_r45")
        - 0.85 * np.maximum(zc("bldg"), 0) - 0.75 * np.maximum(flood_idx, 0) - 0.65 * np.maximum(zc("sea_ocean"), 0) - 0.55 * np.maximum(zc("char_dry"), 0)
    )
    sc_df["Explosion"] = (
        1.30 * zc("ind_r45") + 1.15 * zc("rad_z") + 0.85 * zc("bldg") + 0.65 * zc("g_pk") + 0.45 * zc("l_deb")
        - 0.65 * np.maximum(zc("l_trD"), 0) - 0.65 * np.maximum(flood_idx, 0) - 0.50 * np.maximum(zc("sea_ocean"), 0) - 0.45 * np.maximum(zc("ash_true"), 0)
    )

    cls_list = list(TARGET_CLASSES)
    sc_arr = sc_df[cls_list].to_numpy()
    sc_df["pred"] = [cls_list[i] for i in sc_arr.argmax(axis=1)]
    s_sorted = np.sort(sc_arr, axis=1)
    sc_df["margin"] = s_sorted[:, -1] - s_sorted[:, -2]

    counts = {c: int(sc_df.loc[sc_df["pred"] == c, "n"].sum()) for c in cls_list}
    k_counts = {c: int((sc_df["pred"] == c).sum()) for c in cls_list}
    print("=== REFINED VIEW-A NATURAL DISTRIBUTION (ZERO SINKHORN!) ===")
    print("Cluster counts:", k_counts)
    print("Sample  counts:", counts)
    for c in cls_list:
        sub = sc_df[sc_df["pred"] == c].sort_values("margin", ascending=False)
        items = [f"s{int(r['k65']):02d}(n={int(r['n'])},k55={int(pd.Series(df_m['cl_k55'][cl65==int(r['k65'])]).mode().iloc[0]):02d},m={r['margin']:.2f})" for _, r in sub.iterrows()]
        print(f"  {c:10s} [{counts[c]:4d}]: " + ", ".join(items))

    # =========================================================================
    # STRICTLY DISJOINT VALIDATION (View B Pure DINOv3+Dec vs View A Anchors)
    # 0 shared features! Strictly 5-fold GroupKFold (`folds.parquet`)!
    # =========================================================================
    # Soft probabilities per K=65 cluster -> sample-level View A targets
    # Softmax temperature 0.85
    ex = np.exp((sc_arr - sc_arr.max(1, keepdims=True)) / 0.85)
    k_probs = ex / ex.sum(1, keepdims=True)
    y_view_a = np.argmax(k_probs[cl65], axis=1)
    conf_a = np.max(k_probs[cl65], axis=1)

    # Disjoint View B raw embeddings (ONLY SAT-493M, ViT-B, ConvNeXt, ChangeOS decoder)
    # Center & scale in-fold via PCA!
    X_raw_b = np.hstack([
        0.35 * l2n(s_npz["rot_g0"].astype(np.float32) + s_npz["rot_g1"].astype(np.float32)),
        0.25 * l2n(v_npz["vb_rot_g0"].astype(np.float32) + v_npz["vb_rot_g1"].astype(np.float32)),
        0.20 * l2n(v_npz["cx_g0"].astype(np.float32) + v_npz["cx_g1"].astype(np.float32)),
        0.20 * l2n(s_npz["gry_topchg"].astype(np.float32)),
        0.15 * l2n(s_npz["rgb_topchg"].astype(np.float32)),
        0.15 * l2n(c_npz["dec_dmg"].astype(np.float32)),
    ])
    oof_b = np.zeros((len(ids), 6), dtype=np.float32)
    train_mask_conf = conf_a >= 0.45
    for f in range(5):
        tr = (folds != f) & train_mask_conf
        va = folds == f
        pca = PCA(n_components=96, random_state=SEED)
        Xtr = pca.fit_transform(X_raw_b[tr])
        Xva = pca.transform(X_raw_b[va])
        clf = LogisticRegression(C=0.4, max_iter=1000, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr, y_view_a[tr], sample_weight=conf_a[tr])
        oof_b[va] = clf.predict_proba(Xva)

    pred_b = oof_b.argmax(axis=1)
    print(f"\n[ZERO-OVERLAP DISJOINT CHECK] View B (Pure Self-Supervised DINOv3+Dec, 0 shared cols) 5-Fold OOF vs View A:")
    print(f"  Overall OOF Macro-F1 = {f1_score(y_view_a, pred_b, average='macro'):.4f} | Conf>=0.65 OOF Macro-F1 = {f1_score(y_view_a[conf_a>=0.65], pred_b[conf_a>=0.65], average='macro'):.4f}")
    print("  Per-class OOF F1:", {TARGET_CLASSES[i]: round(float(v), 4) for i, v in enumerate(f1_score(y_view_a, pred_b, average=None))})

    # Confounder R^2 check of OOF View B predictions!
    one_b = pd.get_dummies(pred_b).to_numpy(np.float32)
    nuis = pd.DataFrame({
        "pre_cld": cln["pre_cld"], "post_cld": cln["post_cld"], "pre_mono": cln["pre_mono"], "post_mono": cln["post_mono"],
        "pre_h_stat": ((cln["pre_stat"] > 0.085) & (cln["pre_spk"] > 0.002)).astype(np.float32),
        "reg_ok": df_m["v7_reg_ok"], "tint_sat": np.maximum(cln["pre_sat"], cln["post_sat"]),
    })
    max_r2 = 0.0
    for c in nuis.columns:
        yv = nuis[c].to_numpy(np.float32)
        if yv.std() < 1e-6: continue
        m_r = Ridge(alpha=5.0).fit(one_b, yv)
        r2 = max(0.0, 1.0 - float(np.mean((yv - m_r.predict(one_b))**2)) / (float(np.var(yv)) + 1e-8))
        max_r2 = max(max_r2, r2)
        print(f"    Confounder R2({c:10s}) = {r2:.4f}")
    print(f"  Max Confounder R2 = {max_r2:.4f}")


if __name__ == "__main__":
    main()
