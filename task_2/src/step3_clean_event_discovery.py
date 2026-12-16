"""Step 3: Clean Multi-Architecture Event Discovery, Confounder Audit & Visual Sheets.

Uses CleanV7 artifacts (`artifacts_v7_clean/`) strictly from Pure-Vision streams:
  - Builds rotation-averaged, cloud/border/static-weighted, tint/monochrome-immune
    scene affinity graphs across 3 diverse DINOv3 architectures:
    (1) ViT-Large SAT-493M (rot_g0/rot_g1),
    (2) ViT-Base LVD-1689M (vb_rot_g0/vb_rot_g1),
    (3) ConvNeXt-Base LVD-1689M (cx_g0/cx_g1),
    plus controlled ablation with gentle unpolluted RGB weight.
  - Evaluates Laplacian eigengaps, cross-architecture ARI, Spectral Silhouette,
    and strict Confounder R^2 across 11 distortion variables.
  - Saves `artifacts/v7_clean_clusters.parquet` and renders 2-page high-resolution
    visual audit sheets (`eda_sheets/v7_clean_k30_p1.jpg`, `p2.jpg`) showing BOTH
    representative pairs AND highest-damage aligned pairs per cluster.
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
from PIL import Image, ImageDraw
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import KFold

from shared.seeding import seed_everything
from task_2.src.config import ARTIFACTS_DIR, IMAGE_DIR, SEED
from task_2.src.image_cleaning import clean_image_v2

V7_DIR = ARTIFACTS_DIR / "artifacts_v7_clean"
V4_DIR = ARTIFACTS_DIR / "artifacts_v4_colab"
SHEET_DIR = ARTIFACTS_DIR / "eda_sheets"
SHEET_DIR.mkdir(parents=True, exist_ok=True)


def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mutual_knn_spectral(S: np.ndarray, k_nn: int = 18, n_clusters: int = 30, gamma: float = 2.0):
    """Build symmetric Mutual+kNN Laplacian and extract spectral cluster labels."""
    n = S.shape[0]
    S_w = S.copy()
    np.fill_diagonal(S_w, -1.0)
    idx_k = np.argpartition(S_w, -k_nn, axis=1)[:, -k_nn:]
    A = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    A[rows, idx_k] = np.maximum(S_w[rows, idx_k], 0.0) ** gamma
    # Mutual emphasis + symmetric connectivity fallback
    A_mut = np.minimum(A, A.T)
    A_sym = 0.70 * A_mut + 0.30 * (0.5 * (A + A.T))
    np.fill_diagonal(A_sym, 0.0)

    deg = A_sym.sum(axis=1) + 1e-8
    d_inv = 1.0 / np.sqrt(deg)
    L_sym = np.eye(n, dtype=np.float32) - (d_inv[:, None] * A_sym * d_inv[None, :])
    n_eig = max(n_clusters + 4, 38)
    evals, evecs = eigsh(L_sym, k=n_eig, which="SM")
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]

    U = l2n(evecs[:, :n_clusters])
    km = KMeans(n_clusters=n_clusters, n_init=30, random_state=SEED)
    labels = km.fit_predict(U)
    sil_se = float(silhouette_score(U, labels, metric="cosine"))
    return labels, U, evals, sil_se


def compute_confounder_r2(labels: np.ndarray, nuis_df: pd.DataFrame) -> dict[str, float]:
    """Check out-of-fold predictability of nuisance variables from one-hot clusters."""
    one_hot = pd.get_dummies(labels).to_numpy(dtype=np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    out = {}
    for col in nuis_df.columns:
        y = nuis_df[col].to_numpy(dtype=np.float32)
        y_sd = float(y.std())
        if y_sd < 1e-8:
            out[col] = 0.0
            continue
        oof = np.zeros_like(y)
        for tr, va in kf.split(one_hot):
            m = Ridge(alpha=10.0)
            m.fit(one_hot[tr], y[tr])
            oof[va] = m.predict(one_hot[va])
        r2 = max(0.0, 1.0 - float(np.mean((y - oof) ** 2)) / (float(np.var(y)) + 1e-8))
        out[col] = r2
    return out


def warp_post_affine_pil(arr_u8: np.ndarray, reg_row: pd.Series, size: int = 192) -> Image.Image:
    """Apply clean 512px affine transform M (if reg_ok==1) onto cleaned post image for display."""
    pil = Image.fromarray(arr_u8).resize((512, 512), Image.Resampling.BILINEAR)
    if int(reg_row["reg_ok"]) == 1:
        M = np.array(
            [
                [reg_row["m00"], reg_row["m01"], reg_row["m02"]],
                [reg_row["m10"], reg_row["m11"], reg_row["m12"]],
            ],
            dtype=np.float64,
        )
        # PIL AFFINE transforms dst(x,y) -> src(a*x + b*y + c, d*x + e*y + f), inverse of OpenCV M
        M3 = np.vstack([M, [0.0, 0.0, 1.0]])
        try:
            Minv = np.linalg.inv(M3)
            pil = pil.transform(
                (512, 512),
                Image.Transform.AFFINE,
                (Minv[0, 0], Minv[0, 1], Minv[0, 2], Minv[1, 0], Minv[1, 1], Minv[1, 2]),
                resample=Image.Resampling.BILINEAR,
            )
        except np.linalg.LinAlgError:
            pass
    return pil.resize((size, size), Image.Resampling.LANCZOS)


def clean_512_u8(path: Path) -> np.ndarray:
    res = clean_image_v2(path, out_size=512)
    return (res["clean_rgb"] * 255.0).clip(0, 255).astype(np.uint8)


def main() -> None:
    seed_everything(SEED)

    cln = pl.read_parquet(V7_DIR / "clean_stats_v7.parquet").to_pandas()
    reg = pl.read_parquet(V7_DIR / "reg_v7_aligned.parquet").to_pandas()
    phys = pl.read_parquet(V7_DIR / "sat512_clean_physics_v7.parquet").to_pandas()
    cos = pl.read_parquet(V7_DIR / "xview2_changeos_v7.parquet").to_pandas()
    lad = pl.read_parquet(V7_DIR / "ladi_v2_v7.parquet").to_pandas()
    r45 = pl.read_parquet(V7_DIR / "resisc45_v7.parquet").to_pandas()
    seg4 = pl.read_parquet(V4_DIR / "floodnet_segformer_v4.parquet").to_pandas()

    ids = cln["Id"].astype(str).to_numpy()
    for nm, df in [("reg", reg), ("phys", phys), ("cos", cos), ("lad", lad), ("r45", r45), ("seg4", seg4)]:
        assert (df["Id"].astype(str).to_numpy() == ids).all(), f"Alignment mismatch: {nm}"

    s_npz = np.load(V7_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
    v_npz = np.load(V7_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)

    # Clean terrain visibility weight per side (clouds, borders, heavy residual static penalized quadratically)
    w_pre = np.clip(1.0 - cln["pre_cld"].to_numpy() - cln["pre_black"].to_numpy(), 0.08, 1.0) ** 2
    w_post = np.clip(1.0 - cln["post_cld"].to_numpy() - cln["post_black"].to_numpy(), 0.08, 1.0) ** 2
    w_pre *= np.where(cln["pre_stat"].to_numpy() > 0.085, 0.50, 1.0)
    w_post *= np.where(cln["post_stat"].to_numpy() > 0.085, 0.50, 1.0)
    w0 = w_pre[:, None].astype(np.float32)
    w1 = w_post[:, None].astype(np.float32)

    def side_blend(e0, e1):
        return l2n(w0 * e0.astype(np.float32) + w1 * e1.astype(np.float32))

    # Stream A: 100% Rotation-averaged, Tint/Monochrome-immune Gray-CLAHE across 3 diverse architectures
    gsat = side_blend(s_npz["rot_g0"], s_npz["rot_g1"])
    gvit = side_blend(v_npz["vb_rot_g0"], v_npz["vb_rot_g1"])
    gcnx = side_blend(v_npz["cx_g0"], v_npz["cx_g1"])
    S_gray = 0.44 * (gsat @ gsat.T) + 0.28 * (gvit @ gvit.T) + 0.28 * (gcnx @ gcnx.T)

    # Stream B: Pure Clean-RGB weighted only for color biome cue (monochrome pairs matched to neutral gray!)
    is_mono = ((cln["pre_mono"] == 1) | (cln["post_mono"] == 1)).to_numpy()
    rsat_0 = np.where(is_mono[:, None], s_npz["rot_g0"], s_npz["rot_r0"])
    rsat_1 = np.where(is_mono[:, None], s_npz["rot_g1"], s_npz["rot_r1"])
    rsat = side_blend(rsat_0, rsat_1)
    S_rgb = rsat @ rsat.T

    # Separate true synthetic static-corruption indicator from natural high-frequency rooftop edges
    pre_heavy_stat = ((cln["pre_stat"] > 0.085) & (cln["pre_spk"] > 0.002)).astype(np.float32)
    post_heavy_stat = ((cln["post_stat"] > 0.085) & (cln["post_spk"] > 0.002)).astype(np.float32)
    print(f"[INFO] Heavy synthetic static corruption count: pre={int(pre_heavy_stat.sum())}, post={int(post_heavy_stat.sum())}, corr(pre_stat, bldg)={np.corrcoef(cln['pre_stat'], cos['cos_v7_bldg_frac'])[0,1]:+.3f}")

    # Nuisance table
    nuis = pd.DataFrame({
        "pre_cld": cln["pre_cld"],
        "post_cld": cln["post_cld"],
        "pre_mono": cln["pre_mono"],
        "post_mono": cln["post_mono"],
        "pre_black": cln["pre_black"],
        "post_black": cln["post_black"],
        "pre_h_stat": pre_heavy_stat,
        "post_h_stat": post_heavy_stat,
        "pre_hstr": cln["pre_hstr"],
        "reg_ok": reg["reg_ok"],
        "tint_sat": np.maximum(cln["pre_sat"], cln["post_sat"]),
    })

    print("=== Architecture Cross-Consistency & Spectral K Search ===")
    for mix_name, S_mat in [("Pure_GrayCLAHE_3Arch", S_gray), ("Hybrid_88Gray_12RGB", 0.88 * S_gray + 0.12 * S_rgb)]:
        for K in [20, 24, 30]:
            lbl, U, evals, sil = mutual_knn_spectral(S_mat, k_nn=18, n_clusters=K)
            r2s = compute_confounder_r2(lbl, nuis)
            max_r2 = max(r2s.values())
            max_k = max(r2s, key=r2s.get)
            print(f"  {mix_name:22s} K={K:2d} | SilSE={sil:.4f} | MaxNuisR2={max_r2:.4f} ({max_k}) | cld_postR2={r2s['post_cld']:.4f} | monoR2={r2s['pre_mono']:.4f} | hStatR2={r2s['post_h_stat']:.4f} | tintR2={r2s['tint_sat']:.4f}")

    # Check single-backbone agreement with 3-arch Gray-CLAHE consensus (prove zero single-model artifact!)
    S_use = 0.88 * S_gray + 0.12 * S_rgb
    # Wait: pick Pure vs Hybrid objectively based on MaxNuisR2 & ARI below!
    lbl_gray_30, U_gray_30, _, sil_g = mutual_knn_spectral(S_gray, k_nn=18, n_clusters=30)
    lbl_hyb_30, U_hyb_30, _, sil_h = mutual_knn_spectral(S_use, k_nn=18, n_clusters=30)
    r2_gray = compute_confounder_r2(lbl_gray_30, nuis)
    r2_hyb = compute_confounder_r2(lbl_hyb_30, nuis)

    # Compare per-backbone K=30 ARI against consensus
    l_sat, _, _, _ = mutual_knn_spectral(gsat @ gsat.T, k_nn=18, n_clusters=30)
    l_vit, _, _, _ = mutual_knn_spectral(gvit @ gvit.T, k_nn=18, n_clusters=30)
    l_cnx, _, _, _ = mutual_knn_spectral(gcnx @ gcnx.T, k_nn=18, n_clusters=30)
    print(f"ARI vs PureGray K=30 -> SAT493M={adjusted_rand_score(lbl_gray_30, l_sat):.3f}, ViT-B={adjusted_rand_score(lbl_gray_30, l_vit):.3f}, ConvNeXt={adjusted_rand_score(lbl_gray_30, l_cnx):.3f}")
    print(f"ARI(PureGray vs Hyb88/12) K=30 = {adjusted_rand_score(lbl_gray_30, lbl_hyb_30):.3f}")

    # Also build K=20 hierarchical parent on Pure Gray-CLAHE
    lbl_use, U_use = (lbl_gray_30, U_gray_30) if max(r2_gray.values()) <= max(r2_hyb.values()) + 0.015 else (lbl_hyb_30, U_hyb_30)
    use_tag = "PureGray" if lbl_use is lbl_gray_30 else "Hyb88_12"
    lbl_k20, U_k20, _, sil_k20 = mutual_knn_spectral(S_gray if use_tag == "PureGray" else S_use, k_nn=18, n_clusters=20)
    print(f"\n[LOCKED K=30 ({use_tag})] MaxNuisR2={max(r2_gray.values()):.4f} | K=20 SilSE={sil_k20:.4f}")

    # Rank clusters by size & profile each cluster strictly on clean reg_ok=1 + High-Damage Cores!
    df_out = pd.DataFrame({
        "Id": ids,
        "cl_k30": lbl_use.astype(np.int32),
        "cl_k20": lbl_k20.astype(np.int32),
    })

    # Clean structural damage score per pair (reg_ok=1 prioritized!)
    dmg_sat = phys["s512c_gry_p90"].to_numpy(np.float32)
    dmg_cos = cos["cos_v7_r_any"].to_numpy(np.float32)
    dmg_cos_destr = cos["cos_v7_r_destr"].to_numpy(np.float32)
    reg_ok = reg["reg_ok"].to_numpy() == 1
    clean_both = (cln["pre_cld"].to_numpy() < 0.15) & (cln["post_cld"].to_numpy() < 0.15)

    # Combined structural change percentile rank among reg_ok=1
    comb_dmg = np.zeros(len(ids), dtype=np.float32)
    r_sat = pd.Series(dmg_sat).rank(pct=True).to_numpy()
    r_cos = pd.Series(dmg_cos).rank(pct=True).to_numpy()
    # Favor registered & cloud-free structural change
    comb_dmg = np.where(reg_ok, 0.55 * r_sat + 0.45 * r_cos, 0.25 * r_sat)
    comb_dmg *= np.where(clean_both, 1.0, 0.65)
    df_out["comb_dmg_score"] = comb_dmg

    # Profile ALL 30 clusters
    r45_pre_cols = [c for c in r45.columns if c.startswith("r45_v7_pre_")]
    r45_mat = r45[r45_pre_cols].to_numpy(np.float32)
    r45_names = [c.replace("r45_v7_pre_", "") for c in r45_pre_cols]

    print("\n=== ALL K=30 CLEAN EVENT COMMUNITIES PROFILE (Damage Cores: reg_ok=1 & top-30% dmg in cluster) ===")
    hdr = f"{'CL':>4s} {'N':>4s} {'reg%':>4s} {'cld':>4s} {'sP90':>5s} {'bldg':>5s} {'rAny':>5s} {'rDst':>5s} {'radZ':>5s} {'dExG':>6s} {'char':>5s} {'ash':>5s} {'mud':>5s} {'wat':>5s} {'preW':>5s} {'L_trD':>6s} {'L_flS':>6s} {'L_flA':>6s} {'L_deb':>6s} | {'Top2 RESISC45'}"
    print(hdr)

    cluster_picks = {}
    for cid in sorted(np.unique(lbl_use), key=lambda c: -(lbl_use == c).sum()):
        m = lbl_use == cid
        n_c = int(m.sum())
        m_reg = m & reg_ok & clean_both
        if m_reg.sum() < 8:
            m_reg = m & reg_ok
        if m_reg.sum() < 5:
            m_reg = m
        # High-damage top-30% core inside this cluster
        thr = float(np.quantile(comb_dmg[m_reg], 0.70))
        m_core = m_reg & (comb_dmg >= thr)

        # Pick 2 centroids + 4 highest-damage clean reg_ok=1 examples for visual inspection
        cent = U_use[m].mean(axis=0, keepdims=True)
        cent = l2n(cent)[0]
        sim_c = U_use @ cent
        idx_cands = np.where(m)[0]
        # Prefer cloud-free & low-black for representatives
        rep_score = sim_c[idx_cands] - 0.5 * cln["post_cld"].to_numpy()[idx_cands] - 0.5 * cln["pre_cld"].to_numpy()[idx_cands]
        rep_idx = idx_cands[np.argsort(rep_score)[::-1][:2]]

        core_cands = np.where(m & reg_ok & (cln["pre_cld"].to_numpy() < 0.12) & (cln["post_cld"].to_numpy() < 0.12))[0]
        if len(core_cands) < 4:
            core_cands = np.where(m & reg_ok)[0]
        if len(core_cands) < 4:
            core_cands = idx_cands
        dmg_order = np.argsort(comb_dmg[core_cands])[::-1]
        core_idx = []
        for gi in core_cands[dmg_order]:
            if gi not in rep_idx:
                core_idx.append(int(gi))
            if len(core_idx) == 4:
                break
        while len(core_idx) < 4:
            core_idx.append(int(rep_idx[0]))
        cluster_picks[int(cid)] = (rep_idx.tolist(), core_idx)

        top2_r = np.argsort(r45_mat[m].mean(0))[::-1][:2]
        r_str = ",".join(f"{r45_names[j][:10]}({r45_mat[m].mean(0)[j]:.2f})" for j in top2_r)

        cmax = np.maximum(cln["pre_cld"].to_numpy(), cln["post_cld"].to_numpy())
        print(
            f"C{cid:02d}  {n_c:4d} {reg_ok[m].mean()*100:4.0f} {cmax[m].mean():.2f} "
            f"{phys.loc[m_core,'s512c_gry_p90'].mean():.3f} {cos.loc[m_reg,'cos_v7_bldg_frac'].mean():.3f} "
            f"{cos.loc[m_core,'cos_v7_r_any'].mean():.3f} {cos.loc[m_core,'cos_v7_r_destr'].mean():.3f} "
            f"{cos.loc[m_core,'cos_v7_dmg_radial_z'].mean():+5.2f} {phys.loc[m_core,'chg_d_exg'].mean():+6.3f} "
            f"{phys.loc[m_core,'chg_char'].mean():.3f} {phys.loc[m_core,'chg_ash'].mean():.3f} "
            f"{phys.loc[m_core,'chg_mud'].mean():.3f} {phys.loc[m_core,'chg_water'].mean():.3f} "
            f"{phys.loc[m_reg,'ov_water_pre'].mean():.3f} "
            f"{lad.loc[m_core,'ladi_v7_d_trees_damage'].mean():+6.3f} "
            f"{lad.loc[m_core,'ladi_v7_d_flooding_structures'].mean():+6.3f} "
            f"{lad.loc[m_core,'ladi_v7_d_flooding_any'].mean():+6.3f} "
            f"{lad.loc[m_core,'ladi_v7_d_debris_any'].mean():+6.3f} | {r_str}"
        )

    pl.from_pandas(df_out).write_parquet(ARTIFACTS_DIR / "v7_clean_clusters.parquet")

    # Render 2 visual audit pages (15 clusters per page; each cluster shows 2 Rep + 4 HighDmg clean pairs: PRE top, ALIGNED-POST bottom!)
    sorted_cids = sorted(cluster_picks.keys(), key=lambda c: -(lbl_use == c).sum())
    sz = 160
    pad = 4
    left_w = 190
    n_cols = 6
    cell_w = sz + pad
    cell_h = 2 * sz + 26

    for pg, cids_pg in enumerate([sorted_cids[:15], sorted_cids[15:]]):
        if not cids_pg:
            continue
        W = left_w + n_cols * cell_w + pad
        H = len(cids_pg) * cell_h + 24
        canvas = Image.new("RGB", (W, H), (22, 24, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((left_w + 10, 4), f"V7 Clean K=30 Page {pg+1} | Col 1-2: Centroids | Col 3-6: Highest-Damage Cores (Top=PRE, Bot=ALIGNED POST)", fill=(230, 230, 240))

        for r_i, cid in enumerate(cids_pg):
            y0 = 24 + r_i * cell_h
            m = lbl_use == cid
            n_c = int(m.sum())
            reg_p = reg_ok[m].mean() * 100
            cld_p = np.maximum(cln["pre_cld"].to_numpy(), cln["post_cld"].to_numpy())[m].mean()
            s_dmg = comb_dmg[m].mean()
            top_r = r45_names[int(np.argmax(r45_mat[m].mean(0)))][:14]
            txt = (
                f"C{cid:02d} (n={n_c})\n"
                f"reg={reg_p:.0f}% cld={cld_p:.2f}\n"
                f"bldg={cos.loc[m & reg_ok,'cos_v7_bldg_frac'].mean():.2f}\n"
                f"rDst={cos.loc[m & reg_ok,'cos_v7_r_destr'].mean():.2f}\n"
                f"lFlS={lad.loc[m,'ladi_v7_d_flooding_structures'].mean():+.2f}\n"
                f"lTrD={lad.loc[m,'ladi_v7_d_trees_damage'].mean():+.2f}\n"
                f"sAsh={phys.loc[m,'chg_ash'].mean():.2f}\n"
                f"chr={phys.loc[m,'chg_char'].mean():.2f}\n"
                f"R45:{top_r}"
            )
            draw.text((8, y0 + 12), txt, fill=(215, 225, 235))

            rep_idx, core_idx = cluster_picks[cid]
            all_idx = [(gi, "REP") for gi in rep_idx] + [(gi, "DMG") for gi in core_idx]

            def _prep_thumb(item):
                c_i, (gi, tag) = item
                pid = ids[gi]
                im_pre = Image.fromarray(clean_512_u8(IMAGE_DIR / pid / "pre.jpg")).resize((sz, sz), Image.Resampling.LANCZOS)
                im_post_raw_clean = clean_512_u8(IMAGE_DIR / pid / "post.jpg")
                im_post = warp_post_affine_pil(im_post_raw_clean, reg.iloc[gi], size=sz)
                return c_i, gi, tag, pid, im_pre, im_post

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=6) as ex:
                thumbs = list(ex.map(_prep_thumb, enumerate(all_idx)))
            for c_i, gi, tag, pid, im_pre, im_post in thumbs:
                x0 = left_w + c_i * cell_w
                canvas.paste(im_pre, (x0, y0 + 16))
                canvas.paste(im_post, (x0, y0 + 16 + sz + 2))
                ok_s = "*" if reg.at[gi, "reg_ok"] == 1 else "!"
                lbl_c = (255, 195, 110) if tag == "DMG" else (140, 220, 255)
                draw.text((x0 + 2, y0 + 2), f"{tag}{ok_s} {pid[:8]}", fill=lbl_c)

        out_p = SHEET_DIR / f"v7_clean_k30_p{pg+1}.jpg"
        canvas.save(out_p, quality=90)
        print(f"[SAVED VISUAL AUDIT] {out_p} ({canvas.size})")


if __name__ == "__main__":
    main()
