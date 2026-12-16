"""Step 4a: Assemble Leakage-Free CleanV7 Master Feature Matrix & Audit 6-Class Evidence.

Combines:
  1. Pure CleanV7 metadata & restoration cues (`clean_stats_v7`, `reg_v7_aligned`)
  2. Clean ChangeOS xView2 bitemporal damage & radial epicenter geometry (`reg_ok=1` gated!)
  3. Clean SAT512 structural change & changed-pixel physical cues (`char`, `ash`, `mud`, `water`, `d_exg`, `d_grad`, `dist_water`, `near_water`)
  4. Clean Cloud-Masked MITLL LADI-v2 aerial disaster logits & qmax deltas
  5. Clean Cloud-Masked ConvNeXt RESISC45 satellite scene classes & deltas
  6. Cloud-filtered (`cld < 0.15` weighted) V4 SegFormer LoveDA/FloodNet/RescueNet cues
  7. In-fold nuisance residualization + Cross-View (`View A` Disaster Cues vs `View B` Pure DINOv3) audit across K=65 tight sites.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import RobustScaler

from shared.seeding import seed_everything
from task_2.src.config import ARTIFACTS_DIR, SEED, TARGET_CLASSES

V7_DIR = ARTIFACTS_DIR / "artifacts_v7_clean"
V4_DIR = ARTIFACTS_DIR / "artifacts_v4_colab"


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def robust_z(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    ref = x[mask] if (mask is not None and mask.sum() > 20) else x
    med = float(np.median(ref))
    iqr = float(np.percentile(ref, 75) - np.percentile(ref, 25))
    sd = max(iqr / 1.349, float(ref.std()) * 0.5, 1e-5)
    return np.clip((x - med) / sd, -4.5, 4.5)


def main() -> None:
    seed_everything(SEED)

    cln = pl.read_parquet(V7_DIR / "clean_stats_v7.parquet").to_pandas()
    reg = pl.read_parquet(V7_DIR / "reg_v7_aligned.parquet").to_pandas()
    phys = pl.read_parquet(V7_DIR / "sat512_clean_physics_v7.parquet").to_pandas()
    cos = pl.read_parquet(V7_DIR / "xview2_changeos_v7.parquet").to_pandas()
    lad = pl.read_parquet(V7_DIR / "ladi_v2_v7.parquet").to_pandas()
    r45 = pl.read_parquet(V7_DIR / "resisc45_v7.parquet").to_pandas()
    seg4 = pl.read_parquet(V4_DIR / "floodnet_segformer_v4.parquet").to_pandas()
    cl_df = pl.read_parquet(ARTIFACTS_DIR / "v7_clean_clusters.parquet").to_pandas()
    folds = pl.read_parquet(ARTIFACTS_DIR / "folds.parquet").to_pandas()

    ids = cln["Id"].astype(str).to_numpy()
    for nm, d in [("reg", reg), ("phys", phys), ("cos", cos), ("lad", lad), ("r45", r45), ("seg4", seg4), ("cl", cl_df), ("folds", folds)]:
        assert (d["Id"].astype(str).to_numpy() == ids).all(), f"ID mismatch: {nm}"

    s_npz = np.load(V7_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
    v_npz = np.load(V7_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)
    l_npz = np.load(V7_DIR / "ladi_v2_embs_v7.npz", allow_pickle=True)
    c_npz = np.load(V7_DIR / "xview2_changeos_embs_v7.npz", allow_pickle=True)
    man = np.load(ARTIFACTS_DIR / "v7_clean_manifold.npz", allow_pickle=True)

    reg_ok = reg["reg_ok"].to_numpy() == 1
    cmax = np.maximum(cln["pre_cld"].to_numpy(), cln["post_cld"].to_numpy())
    low_cld = cmax < 0.14
    clean_vis = np.clip(1.0 - cmax, 0.05, 1.0) ** 2

    # 1. Clean self-consistency features (embedding deltas weighted by clean visibility)
    def cos_pair(a, b):
        return (l2n(a) * l2n(b)).sum(axis=1)

    cols_dict: dict[str, np.ndarray] = {
        "Id": ids,
        "fold": folds["fold"].to_numpy(np.int32),
        "cl_k30": cl_df["cl_k30"].to_numpy(np.int32),
        "cl_k55": cl_df["cl_k55"].to_numpy(np.int32),
        "cl_k65": cl_df["cl_k65"].to_numpy(np.int32),
        "v7_reg_ok": reg_ok.astype(np.float32),
        "v7_cmax": cmax.astype(np.float32),
        "v7_vis_w": clean_vis.astype(np.float32),
        "v7_sat512_gry_cos": cos_pair(s_npz["gry_pre"], s_npz["gry_post"]),
        "v7_sat512_rgb_cos": cos_pair(s_npz["rgb_pre"], s_npz["rgb_post"]),
        "v7_sat224_gry_cos": cos_pair(s_npz["rot_g0"], s_npz["rot_g1"]),
        "v7_vitb_gry_cos": cos_pair(v_npz["vb_rot_g0"], v_npz["vb_rot_g1"]),
        "v7_cnx_gry_cos": cos_pair(v_npz["cx_g0"], v_npz["cx_g1"]),
        "v7_ladi_cos": cos_pair(l_npz["ladi_pre"], l_npz["ladi_post"]),
        "v7_r45_cos": cos_pair(v_npz["r45_e0"], v_npz["r45_e1"]),
    }

    # Compute additional spatial damage dispersion features strictly from clean gry_dmg32 & cos dmg_grid32!
    gd32 = s_npz["gry_dmg32"].astype(np.float32)
    cd32 = c_npz["dmg_grid32"].astype(np.float32)
    yy, xx = np.mgrid[0:32, 0:32]

    g_p99, g_p95, g_med, g_std, g_com_dist = [], [], [], [], []
    c_p99, c_n_hot = [], []
    for i in range(len(ids)):
        gm = np.maximum(gd32[i], 0.0)
        g_p99.append(float(np.percentile(gm, 99.0)))
        g_p95.append(float(np.percentile(gm, 95.0)))
        g_med.append(float(np.median(gm)))
        g_std.append(float(gm.std()))
        thr = float(np.percentile(gm, 88.0))
        hot = np.where(gm >= thr, gm, 0.0)
        s_hot = float(hot.sum()) + 1e-6
        cy = float((yy * hot).sum() / s_hot)
        cx = float((xx * hot).sum() / s_hot)
        rms_spread = float(np.sqrt(((yy - cy) ** 2 + (xx - cx) ** 2) * hot).sum() / s_hot)
        g_com_dist.append(rms_spread)

        cm = np.maximum(cd32[i], 0.0)
        c_p99.append(float(np.percentile(cm, 99.0)))
        c_n_hot.append(float((cm > 0.15).mean()))

    cols_dict["v7_g32_p99"] = np.array(g_p99, dtype=np.float32)
    cols_dict["v7_g32_p95"] = np.array(g_p95, dtype=np.float32)
    cols_dict["v7_g32_med"] = np.array(g_med, dtype=np.float32)
    cols_dict["v7_g32_std"] = np.array(g_std, dtype=np.float32)
    cols_dict["v7_g32_com_spread"] = np.array(g_com_dist, dtype=np.float32)
    cols_dict["v7_g32_peak_ratio"] = np.clip((cols_dict["v7_g32_p99"] - cols_dict["v7_g32_med"]) / (cols_dict["v7_g32_std"] + 1e-4), 0.0, 10.0)
    cols_dict["v7_c32_p99"] = np.where(reg_ok, np.array(c_p99, dtype=np.float32), 0.0)
    cols_dict["v7_c32_hotfrac"] = np.where(reg_ok, np.array(c_n_hot, dtype=np.float32), 0.0)

    # Merge clean V7 tables
    for c in phys.columns:
        if c != "Id":
            cols_dict[c] = phys[c].to_numpy(np.float32)
    for c in cos.columns:
        if c != "Id":
            v = cos[c].to_numpy(np.float32)
            if not c.endswith("bldg_frac") and not c.endswith("f_nodmg"):
                v = np.where(reg_ok, v, 0.0)
            cols_dict[c] = v
    for c in lad.columns:
        if c != "Id":
            cols_dict[c] = lad[c].to_numpy(np.float32)
    for c in r45.columns:
        if c != "Id":
            cols_dict[c] = r45[c].to_numpy(np.float32)

    seg_keep = [c for c in seg4.columns if c != "Id" and any(k in c for k in ("water", "flood", "forest", "building", "barren", "debris", "destruction", "tree"))]
    for c in seg_keep:
        v = seg4[c].to_numpy(np.float32)
        if "_d_" in c or "_hard_" in c:
            v = v * clean_vis.astype(np.float32)
        cols_dict[f"v4s_{c}"] = v

    for k, arr in list(cols_dict.items()):
        if k not in ("Id", "fold", "cl_k30", "cl_k55", "cl_k65"):
            cols_dict[k] = np.nan_to_num(arr.astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)

    df_m = pd.DataFrame(cols_dict)

    out_pq = ARTIFACTS_DIR / "features_v7_master.parquet"
    pl.from_pandas(df_m).write_parquet(out_pq)
    print(f"[SAVED MASTER V7] {out_pq} shape={df_m.shape}")

    # =========================================================================
    # CROSS-CHECK NATURAL DISASTER EVIDENCE ON K=65 PURE COMMUNITIES!
    # Strictly evaluates high-damage clean cores + pre-disaster land context
    # =========================================================================
    cl65 = df_m["cl_k65"].to_numpy()
    high_core = reg_ok & low_cld & (
        (df_m["cos_v7_r_any"] > 0.05)
        | (df_m["v7_g32_p95"] > np.quantile(df_m["v7_g32_p95"][reg_ok], 0.72))
        | (df_m["ladi_v7_d_debris_any"] > 0.05)
        | (df_m["ladi_v7_d_trees_damage"] > 0.12)
        | (df_m["ladi_v7_d_flooding_structures"] > 0.02)
    )
    print(f"Identified {high_core.sum()}/3180 clean reg_ok=1 high-damage core pairs")

    # Compute cluster-level clean profiles across View A disaster cues
    bldg = df_m["cos_v7_bldg_frac"].to_numpy()
    r_any = df_m["cos_v7_r_any"].to_numpy()
    r_dst = df_m["cos_v7_r_destr"].to_numpy()
    rad_z = df_m["cos_v7_dmg_radial_z"].to_numpy()
    g_rad = df_m["s512c_gry_radial_z"].to_numpy()
    g_pk = df_m["v7_g32_peak_ratio"].to_numpy()
    char = df_m["chg_char"].to_numpy()
    dark = df_m["chg_darken"].to_numpy()
    ash = df_m["chg_ash"].to_numpy()
    mud = df_m["chg_mud"].to_numpy()
    wat = df_m["chg_water"].to_numpy()
    preW = df_m["ov_water_pre"].to_numpy()
    nWat = df_m["chg_near_water"].to_numpy()
    dExG = df_m["chg_d_exg"].to_numpy()
    dGrd = df_m["chg_d_grad"].to_numpy()

    l_trD = df_m["ladi_v7_d_trees_damage"].to_numpy()
    l_flS = df_m["ladi_v7_d_flooding_structures"].to_numpy()
    l_flA = df_m["ladi_v7_d_flooding_any"].to_numpy()
    l_deb = df_m["ladi_v7_d_debris_any"].to_numpy()
    l_bmn = df_m["ladi_v7_d_buildings_minor_or_greater"].to_numpy()
    l_wat_post = df_m["ladi_v7_post_water_any"].to_numpy()

    r45_beach = df_m["r45_v7_pre_beach"].to_numpy() + df_m["r45_v7_pre_island"].to_numpy() + df_m["r45_v7_pre_ship"].to_numpy() + df_m["r45_v7_pre_harbor"].to_numpy()
    r45_ind = df_m["r45_v7_pre_industrial_area"].to_numpy() + df_m["r45_v7_pre_commercial_area"].to_numpy() + df_m["r45_v7_pre_palace"].to_numpy()
    r45_res = df_m["r45_v7_pre_dense_residential"].to_numpy() + df_m["r45_v7_pre_medium_residential"].to_numpy()
    r45_for = df_m["r45_v7_pre_forest"].to_numpy() + df_m["r45_v7_pre_chaparral"].to_numpy()
    r45_sub_hurr = df_m["r45_v7_pre_golf_course"].to_numpy() + df_m["r45_v7_pre_medium_residential"].to_numpy() + df_m["r45_v7_pre_wetland"].to_numpy()
    r45_volc_terr = df_m["r45_v7_pre_desert"].to_numpy() + df_m["r45_v7_pre_mountain"].to_numpy() + df_m["r45_v7_pre_river"].to_numpy()

    v4_wat = df_m["v4s_fn_d_water"].to_numpy() if "v4s_fn_d_water" in df_m.columns else np.zeros(len(ids))
    v4_flb = df_m["v4s_fld_d_building_flooded"].to_numpy() if "v4s_fld_d_building_flooded" in df_m.columns else np.zeros(len(ids))

    # Build clean K=65 summary matrix using high-damage cores in each cluster
    c_rows = []
    for k in range(65):
        m = cl65 == k
        mc = m & high_core
        if mc.sum() < 4:
            mc = m & reg_ok & low_cld
        if mc.sum() < 3:
            mc = m
        mr = m & reg_ok
        if mr.sum() < 3:
            mr = m
        c_rows.append({
            "k65": k, "n": int(m.sum()), "bldg": float(bldg[mr].mean()),
            "r_any": float(r_any[mc].mean()), "r_dst": float(r_dst[mc].mean()),
            "rad_z": float(rad_z[mc].mean()), "g_pk": float(g_pk[mc].mean()),
            "char": float(np.quantile(char[mr], 0.85)), "dark": float(np.quantile(dark[mr], 0.85)),
            "ash": float(np.quantile(ash[mr], 0.85)), "mud": float(np.quantile(mud[mr], 0.85)),
            "wat": float(wat[mc].mean()), "preW": float(preW[mr].mean()), "nWat": float(nWat[mc].mean()),
            "dExG": float(dExG[mc].mean()), "dGrd": float(dGrd[mc].mean()),
            "l_trD": float(np.quantile(l_trD[m], 0.85)), "l_flS": float(np.quantile(l_flS[m], 0.85)),
            "l_flA": float(np.quantile(l_flA[m], 0.85)), "l_deb": float(np.quantile(l_deb[m], 0.85)),
            "l_bmn": float(np.quantile(l_bmn[m], 0.85)), "l_wat": float(l_wat_post[m].mean()),
            "r45_beach": float(r45_beach[m].mean()), "r45_ind": float(r45_ind[m].mean()),
            "r45_res": float(r45_res[m].mean()), "r45_for": float(r45_for[m].mean()),
            "r45_sub": float(r45_sub_hurr[m].mean()), "r45_volc": float(r45_volc_terr[m].mean()),
            "v4_wat": float(v4_wat[m].mean()), "v4_flb": float(v4_flb[m].mean()),
        })
    cdf = pd.DataFrame(c_rows)

    def zc(col):
        v = cdf[col].to_numpy(np.float32)
        return (v - v.mean()) / max(v.std(), 1e-5)

    # Pure View-A First-Principles Physical Logits (NOT tuned on LB; inspect what natural classes emerge!)
    sc_df = pd.DataFrame({"k65": cdf["k65"], "n": cdf["n"]})
    # Earthquake: Dense urban/village buildings + widespread structural/debris collapse - coastal/flood - high single-point explosion - heavy ash/char
    sc_df["Earthquake"] = (
        1.25 * zc("bldg") + 0.85 * zc("r45_res") + 0.80 * zc("r_dst") + 0.65 * zc("l_deb") + 0.45 * zc("r_any")
        - 0.65 * np.maximum(zc("preW"), 0) - 0.55 * np.maximum(zc("l_flS"), 0) - 0.45 * np.maximum(zc("rad_z"), 0) - 0.50 * np.maximum(zc("ash"), 0) - 0.50 * np.maximum(zc("char"), 0)
    )
    # Fire: Dark char + severe tree/veg loss + WUI burned shells - ash matte smoothing - flooding/water
    sc_df["Fire"] = (
        1.15 * zc("char") + 0.80 * zc("dark") + 0.70 * zc("r45_for") + 0.60 * zc("l_trD") - 0.45 * zc("dExG") + 0.45 * np.maximum(zc("r_dst"), 0) * (zc("bldg") > -0.3)
        - 0.80 * np.maximum(zc("l_flS"), 0) - 0.75 * np.maximum(zc("preW"), 0) - 0.65 * np.maximum(zc("wat"), 0) - 0.55 * np.maximum(zc("ash"), 0)
    )
    # Hurricane: Trees damage + structural & general inland flooding + suburban/golf/wetland + minor/major building damage
    sc_df["Hurricane"] = (
        1.20 * zc("l_flS") + 0.85 * zc("l_flA") + 0.80 * zc("l_trD") + 0.75 * zc("r45_sub") + 0.55 * zc("v4_flb") + 0.40 * zc("wat")
        - 0.65 * np.maximum(zc("preW"), 0) * np.maximum(zc("r45_beach"), 0) - 0.60 * np.maximum(zc("ash"), 0) - 0.40 * np.maximum(zc("r_dst"), 0)
    )
    # Tsunami: Pre-existing ocean/beach/harbor/island water + coastal water surge + near-water change + low bldg inland suburb
    sc_df["Tsunami"] = (
        1.25 * zc("preW") + 1.15 * zc("r45_beach") + 0.85 * zc("wat") + 0.75 * zc("nWat") + 0.60 * zc("l_wat") + 0.40 * zc("v4_wat")
        - 0.50 * np.maximum(zc("ash"), 0) - 0.40 * np.maximum(zc("r45_for"), 0)
    )
    # Volcano: Ash matte blanket + dark lava/lahar mud + gradient loss (-dGrd) + mountain/desert slopes - flooding - dense urban
    sc_df["Volcano"] = (
        1.30 * zc("ash") + 0.90 * zc("mud") - 0.85 * zc("dGrd") + 0.65 * zc("r45_volc")
        - 0.75 * np.maximum(zc("bldg"), 0) - 0.70 * np.maximum(zc("l_flS"), 0) - 0.60 * np.maximum(zc("preW"), 0) - 0.50 * np.maximum(zc("char"), 0)
    )
    # Explosion: Industrial/Port/Commercial buildings + HIGH focal spatial concentration (rad_z + g_pk) + debris/char
    sc_df["Explosion"] = (
        1.15 * zc("r45_ind") + 1.05 * zc("rad_z") + 0.85 * zc("bldg") + 0.60 * zc("g_pk") + 0.45 * zc("l_deb")
        - 0.60 * np.maximum(zc("l_trD"), 0) - 0.60 * np.maximum(zc("l_flS"), 0) - 0.45 * np.maximum(zc("preW"), 0) * np.maximum(zc("r45_beach"), 0)
    )

    cls_list = list(TARGET_CLASSES)
    scores = sc_df[cls_list].to_numpy()
    sc_df["pred"] = [cls_list[i] for i in scores.argmax(axis=1)]
    s_sorted = np.sort(scores, axis=1)
    sc_df["margin"] = s_sorted[:, -1] - s_sorted[:, -2]

    print("\n=== NATURAL VIEW-A PROTOTYPE DISTRIBUTION (NO SINKHORN!) ===")
    counts = {c: int(sc_df.loc[sc_df["pred"] == c, "n"].sum()) for c in cls_list}
    k_counts = {c: int((sc_df["pred"] == c).sum()) for c in cls_list}
    print("Cluster counts:", k_counts)
    print("Sample  counts:", counts)

    print("\n=== K=65 CLUSTERS GROUPED BY NATURAL PREDICTED CLASS (Audit Every Cluster!) ===")
    for c in cls_list:
        sub = sc_df[sc_df["pred"] == c].sort_values("margin", ascending=False)
        items = []
        for _, rw in sub.iterrows():
            k = int(rw["k65"])
            m = cl65 == k
            k55_m = int(pd.Series(df_m["cl_k55"].to_numpy()[m]).mode().iloc[0])
            k30_m = int(pd.Series(df_m["cl_k30"].to_numpy()[m]).mode().iloc[0])
            items.append(f"s{k:02d}(n={int(rw['n'])},k55={k55_m:02d}/C{k30_m:02d},m={rw['margin']:.2f})")
        print(f"  {c:10s} [{counts[c]:4d}]: " + ", ".join(items))


if __name__ == "__main__":
    main()
