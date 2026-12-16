"""Build completely standalone Google Drive deliverable package in task_2/deliverable_drive/.

Creates:
  - task_2/deliverable_drive/EnteYakin_Task2_Notebook.ipynb (self-contained, RUN_TRAINING=False default)
  - task_2/deliverable_drive/requirements.txt (exact verified .venv package versions)
  - task_2/deliverable_drive/README_PANITIA.md (compliance & verification guide)
  - task_2/deliverable_drive/models/v7_champ_v22/ (all portable fold weights & configs)
  - task_2/deliverable_drive/models/v7_stage_a_cache/ (Stage-A extracted clean descriptors & folds)
"""

from __future__ import annotations

import importlib.metadata as md
import os
import shutil
import sys
import textwrap
from pathlib import Path

import nbformat as nbf
from nbformat.validator import normalize

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from task_2.src.config import ARTIFACTS_DIR, MODELS_DIR, TASK_DIR

DELIV_DIR = TASK_DIR / "deliverable_drive"
V7_DIR = ARTIFACTS_DIR / "artifacts_v7_clean"
V22_MODEL_DIR = MODELS_DIR / "v7_champ_v22"


def load_stage_a_colab_cells() -> list[str]:
    """Extract clean pure-vision Stage-A cells (Cells 3..7) from Colab_Task2_Master_CleanV7.ipynb."""
    nb_v7 = nbf.read(TASK_DIR / "src" / "Colab_Task2_Master_CleanV7.ipynb", as_version=4)
    return [nb_v7.cells[i].source for i in (3, 4, 5, 6, 7)]


def build_notebook_cells() -> list:
    """Create markdown and code cells for standalone EnteYakin_Task2_Notebook.ipynb."""
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# Datavidia Arkavidia 11.0 — Task 2: World Phenomena (`EnteYakin?`)

Notebook **standalone (*self-contained*)** resmi untuk **Task 2: World Phenomena** (Klasifikasi Bencana 6 Kelas dari 3.180 pasang citra satelit `pre.jpg` / `post.jpg`, metrik **Macro F1-Score**).

## Ringkasan Kepatuhan Aturan & Standar Grandmaster
- **100% Pure-Vision & Bebas Kebocoran**: Nol penggunaan LLM, VLM, prompt-based CLIP/SigLIP/SAM, AutoML, data berlabel eksternal, maupun pelabelan manual per-sampel.
- **Mode Default (`RUN_TRAINING = False`)**: Saat juri melakukan **Kernel -> Restart & Run All**, notebook langsung memuat bobot portabel di `./models/v7_champ_v22/` beserta fitur terkalibrasi Stage-A di `./models/v7_stage_a_cache/`, merekonstruksi seluruh fitur fisika domain V22, menjalankan inferensi 5-Fold di seluruh **6 famili model heterogen** (*Cross-View Co-Training* + `CosineResMLP` PyTorch + `LightGBM` + `LightGBM ExtraTrees` + `XGBoost Hist` + `CatBoost`), menerapkan **Weighted + Nested 5-Fold Meta-LogReg Stacking** serta **Symmetrized `S^4` Site-Graph Diffusion**, dan menghasilkan `./submission.csv` yang **0 baris berbeda (`100% identik`)** dengan submisi final Kaggle dalam `< 15 detik` tanpa memerlukan GPU atau koneksi internet.
- **Kode Pelatihan Lengkap Tersedia (`RUN_TRAINING = True`)**: Seluruh pipeline pelatihan deterministik Stage-B (`SEED = 42`, Cross-View Zero-Overlap Round 1 -> Consensus Expansion Round 2 -> 6-Family StratifiedGroupKFold 5-Fold Training -> Meta Stacking -> Diffusion -> Weight Export) beserta referensi arsitektur & ekstraksi Stage-A GPU Colab (`RUN_GPU_STAGE_A = False`) tertulis penuh di bawah `if RUN_TRAINING:`.
- **Bebas Custom Pickle**: Seluruh model disimpan pada format portabel standar (`.pt` PyTorch `state_dict`, `.txt` LightGBM, `.json` XGBoost, `.cbm` CatBoost, `.npz` NumPy/SciPy, dan `.json` metadata).

## Daftar Bobot Pure-Vision Public Pretrained (Stage-A)
1. **Geometric Registration**: `kornia.feature.LoFTR(pretrained='outdoor')` (8-rotation + inverse/CLAHE rescue, Apache-2.0)
2. **Satellite Self-Supervised ViT-L**: `timm/vit_large_patch16_dinov3.sat493m` (`512px` & `224px` 4-rot TTA, grayscale-CLAHE + raw-RGB)
3. **General Vision Foundation ViT-B**: `timm/vit_base_patch16_dinov3.lvd1689m` (4-rot TTA)
4. **Vision Hierarchical CNN**: `timm/convnext_base.dinov3_lvd1689m` (4-rot TTA)
5. **Satellite Scene Classifier (45 kelas)**: `tanganke/convnext-base-224_resisc45_sgd_batch-size-64_lr-0.01_steps-4000`
6. **Bitemporal Building Damage**: `EVER-Z/torchange_example_changeos_swint_on_xview2_best42k` (strict `reg_ok=1` gated)
7. **Aerial Disaster SwinV2-Large**: `MITLL/LADI-v2-classifier-large`
8. **Disaster/Flood Semantic Segmenters**: `wu-pr-gw/segformer-b2-finetuned-with-LoveDA`, `rbh227/floodnet-segformer`, `rbh227/rescuenet-segformer`

## Panduan Verifikasi Penyelenggara
1. Pastikan folder `./models/` (`v7_champ_v22/` & `v7_stage_a_cache/`) sejajar dengan notebook ini.
2. Pastikan `./data/sample_submission.csv` (dan `./data/Fenomena/<Id>/{pre,post}.jpg` jika tersedia) berada di lokasi standar.
3. Biarkan `RUN_TRAINING = False` dan jalankan **Restart & Run All**. Output final tertulis ke `./submission.csv`."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """import gc
import json
import os
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI WAJIB: Default Inference-Only Tanpa Train Ulang
# ==============================================================================
RUN_TRAINING = False        # Set True untuk melatih ulang 5-fold 6 famili secara deterministik
RUN_GPU_STAGE_A = False     # Set True di Colab GPU jika ingin mengekstrak ulang Stage-A dari gambar mentah
SEED = 42
CUSTOM_DATA_DIR = None      # Opsional: isi Path(...) jika folder data berada di lokasi khusus
CUSTOM_MODELS_DIR = None    # Opsional: isi Path(...) jika folder models berada di lokasi khusus

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "8")

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.sparse import csr_matrix
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


seed_everything(SEED)


def resolve_paths():
    cwd = Path.cwd().resolve()
    data_candidates = [
        CUSTOM_DATA_DIR,
        cwd / "data",
        cwd.parent / "data",
        cwd / "task_2" / "data",
    ]
    data_dir = next((Path(p) for p in data_candidates if p is not None and (Path(p) / "sample_submission.csv").exists()), None)

    model_candidates = [
        CUSTOM_MODELS_DIR,
        cwd / "models",
        cwd.parent / "models",
        cwd / "task_2" / "deliverable_drive" / "models",
        cwd / "task_2" / "artifacts" / "models",
    ]
    models_dir = next((Path(p) for p in model_candidates if p is not None and (Path(p) / "v7_champ_v22").exists()), None)
    if models_dir is None:
        raise FileNotFoundError("Folder models/v7_champ_v22 tidak ditemukan!")

    cache_dir = models_dir / "v7_stage_a_cache"
    if not cache_dir.exists():
        alt_cache = cwd / "task_2" / "artifacts" / "artifacts_v7_clean"
        if alt_cache.exists():
            cache_dir = alt_cache
    if not cache_dir.exists():
        raise FileNotFoundError("Folder models/v7_stage_a_cache tidak ditemukan!")

    out_csv = cwd / "submission.csv"
    return data_dir, models_dir, cache_dir, out_csv


DATA_DIR, MODELS_DIR, CACHE_DIR, OUT_CSV = resolve_paths()
V20_DIR = MODELS_DIR / "v7_champ_v22"
TARGET_CLASSES = ("Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion")

print(f"Python={os.sys.version.split()[0]} | numpy={np.__version__} | pandas={pd.__version__} | polars={pl.__version__}")
print(f"lgb={lgb.__version__} | xgb={xgb.__version__} | cat={cb.__version__} | torch={torch.__version__}")
print(f"RUN_TRAINING={RUN_TRAINING} | SEED={SEED}")
print(f"DATA_DIR={DATA_DIR} | V20_DIR={V20_DIR} | CACHE_DIR={CACHE_DIR}")
print(f"OUT_CSV={OUT_CSV}")"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## Bagian 1: Pure-Vision Image Restoration, CleanV7 GPU Extraction Specification & Domain Physics V20

Fungsi di bawah ini mengimplementasikan seluruh transformasi deterministik bebas kebocoran:
1. **`clean_image_v2`** *(Stage-A preprocessing)*: Deteksi awan adaptif berbasis brightness/saturation/local-variance, deteksi batas putar/padding hitam (`<10/255`), masking saluran *scanline* dan *monochrome/salt-pepper*.
2. **`add_v20_physics_cols`**: Fitur pembeda fisik lintas domain murni:
   - **`v20_bldg_vanish` & `v20_wui_fire`**: memisahkan kebakaran pemukiman WUI berhutan (*houses burned to ash* dengan `-d_buildings_any * pre_buildings * pre_trees`) dari ledakan industri maupun gempa.
   - **`v20_ind_ultra` & `v20_blast_true`**: menyaring fokus ledakan kawasan industri/komersial/tangki (`blast_radial_z`) bebas kebocoran pelabuhan Tsunami maupun perumahan padat.
   - **`v20_true_coast`**: mengontraskan garis pantai/pulau/pelabuhan laut + RescueNet water terhadap kanal permukiman pinggiran kota (`Hurricane`) dan sawah terstruktur.
   - **`v20_volc_pure` & `v20_volc_terrain`**: interaksi multiplikatif morfologi vulkanik/tandus × deposit abu/lumpur yang ditekan oleh padang rumput hijau/berteras."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """def l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class CosineResMLP(nn.Module):
    \"\"\"Residual SiLU MLP dengan LayerNorm & Dropout untuk fitur gabungan DINOv3 + Fisika V20.\"\"\"

    def __init__(self, in_dim: int, hid: int = 192, n_cls: int = 6, drop: float = 0.35):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(drop))
        self.res = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(drop), nn.Linear(hid, hid))
        self.head = nn.Linear(hid, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = h + 0.5 * self.res(h)
        return self.head(h)


def add_v20_physics_cols(df_m: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Hitung fitur pembeda fisika bencana bebas-leakage (V20).\"\"\"
    dmg_mag = np.maximum(df_m["cos_v7_r_any"].to_numpy(), 0.35 * np.maximum(df_m["v7_c32_p99"].to_numpy() - 0.10, 0.0))
    blast_rad = df_m["cos_v7_dmg_radial_z"].to_numpy() * np.clip(dmg_mag * 3.5, 0.05, 1.5)
    df_m["v7_blast_weighted_rad"] = blast_rad.astype(np.float32)

    sea_pure = (
        df_m["r45_v7_pre_beach"].to_numpy()
        + df_m["r45_v7_pre_island"].to_numpy()
        + df_m["r45_v7_pre_ship"].to_numpy()
    )
    harbor = df_m["r45_v7_pre_harbor"].to_numpy()
    sub_base = (
        df_m["r45_v7_pre_golf_course"].to_numpy()
        + df_m["r45_v7_pre_medium_residential"].to_numpy()
        + df_m["r45_v7_pre_wetland"].to_numpy()
        + df_m["r45_v7_pre_sparse_residential"].to_numpy()
        + 0.45 * df_m["r45_v7_pre_palace"].to_numpy()
    )
    sub_clean_v2 = sub_base + 0.35 * df_m["r45_v7_pre_river"].to_numpy() + 0.20 * df_m["r45_v7_pre_bridge"].to_numpy()
    dense_res = df_m["r45_v7_pre_dense_residential"].to_numpy()
    farm_base = (
        df_m["r45_v7_pre_rectangular_farmland"].to_numpy()
        + (df_m["r45_v7_pre_terrace"].to_numpy() if "r45_v7_pre_terrace" in df_m.columns else 0.0)
        + (df_m["r45_v7_pre_circular_farmland"].to_numpy() if "r45_v7_pre_circular_farmland" in df_m.columns else 0.0)
    )
    farm_mix = farm_base + 0.50 * df_m["r45_v7_pre_meadow"].to_numpy()

    l_trD = df_m["ladi_v7_d_trees_damage"].to_numpy()
    l_flS = df_m["ladi_v7_d_flooding_structures"].to_numpy()
    l_flA = df_m["ladi_v7_d_flooding_any"].to_numpy()
    l_preT = df_m["ladi_v7_pre_trees_any"].to_numpy()
    l_preB = df_m["ladi_v7_pre_buildings_any"].to_numpy()
    l_dB = df_m["ladi_v7_d_buildings_any"].to_numpy()
    v4_flb = df_m["v4s_fld_d_building_flooded"].to_numpy() if "v4s_fld_d_building_flooded" in df_m.columns else np.zeros(len(df_m), dtype=np.float32)

    # 1. WUI Burn Vanish vs Char
    bldg_vanish = np.maximum(-l_dB - 0.15, 0.0) * np.clip(l_preB, 0.0, 1.0) * np.clip(l_preT, 0.0, 1.0)
    base_wui = (
        df_m["v7_char_dry"].to_numpy()
        * np.clip(0.5 + 3.0 * np.maximum(l_trD, 0.0) + 2.0 * np.maximum(-df_m["chg_d_exg"].to_numpy(), 0.0), 0.2, 2.5)
        * np.exp(-5.0 * np.maximum(l_flS, 0.0))
    )
    ash_wui = (df_m["v7_char_dry"].to_numpy() + 0.65 * df_m["chg_ash"].to_numpy() * np.maximum(-l_dB - 0.15, 0.0)) * (1.0 + 3.0 * bldg_vanish)
    wui_fire_v2 = (base_wui + 0.45 * ash_wui) * np.exp(-5.0 * np.maximum(l_flS, 0.0))

    # 2. Pure Industrial Blast without Coastal Harbor Spillover
    ind_ultra = (
        df_m["r45_v7_pre_industrial_area"].to_numpy()
        + 0.55 * df_m["r45_v7_pre_commercial_area"].to_numpy()
        + (df_m["r45_v7_pre_storage_tank"].to_numpy() if "r45_v7_pre_storage_tank" in df_m.columns else 0.0)
    )
    blast_true_v20 = ind_ultra * np.maximum(blast_rad, 0.05) * np.exp(-4.0 * dense_res) * np.exp(-5.0 * bldg_vanish)

    # 3. True Ocean & Coastal Seawall vs Canals & Farmlands
    rsc_w = df_m["v4s_rsc_pre_water"].to_numpy() if "v4s_rsc_pre_water" in df_m.columns else np.zeros(len(df_m), dtype=np.float32)
    sea_v20 = sea_pure + harbor * np.clip(sea_pure * 6.0 + 0.28, 0.28, 1.0)
    water_any_raw = np.maximum(df_m["ov_water_pre"].to_numpy(), 0.55 * rsc_w)
    true_coast_v20 = water_any_raw * (sea_v20 / (sea_v20 + 0.90 * sub_clean_v2 + 0.60 * farm_mix + 0.06))
    suburb_flood = sub_base * (0.4 + 3.0 * np.maximum(l_flS, 0.0) + 2.0 * np.maximum(l_flA, 0.0) + 2.0 * np.maximum(v4_flb, 0.0))

    # 4. Volcanic Terrain * Ash/Mud Interaction
    fn_bar = df_m["v4s_fn_pre_barren"].to_numpy() if "v4s_fn_pre_barren" in df_m.columns else np.zeros(len(df_m), dtype=np.float32)
    volc_terrain = (
        (0.65 * fn_bar + 0.60 * df_m["r45_v7_post_mountain"].to_numpy() + 0.25 * df_m["r45_v7_post_desert"].to_numpy())
        * np.exp(-3.0 * df_m["r45_v7_pre_meadow"].to_numpy())
        * np.exp(-4.0 * farm_base)
        * np.exp(-2.0 * np.maximum(l_preT - 0.15, 0.0))
    )
    volc_pure = (
        np.power(np.maximum(volc_terrain, 0.0), 0.70)
        * (df_m["v7_ash_true"].to_numpy() + 0.45 * df_m["chg_mud"].to_numpy())
        * np.exp(-3.5 * df_m["r45_v7_pre_meadow"].to_numpy())
        * np.exp(-3.5 * farm_base)
        * np.exp(-3.0 * np.maximum(df_m["chg_d_exg"].to_numpy(), 0.0))
    )
    meadow_trees = df_m["r45_v7_pre_meadow"].to_numpy() + 0.70 * l_preT + 0.65 * farm_base

    df_m["v7_wui_fire"] = base_wui.astype(np.float32)
    df_m["v7_suburb_flood"] = suburb_flood.astype(np.float32)
    df_m["v20_bldg_vanish"] = bldg_vanish.astype(np.float32)
    df_m["v20_wui_fire"] = wui_fire_v2.astype(np.float32)
    df_m["v20_ind_ultra"] = ind_ultra.astype(np.float32)
    df_m["v20_blast_true"] = blast_true_v20.astype(np.float32)
    df_m["v20_sea_v2"] = sea_v20.astype(np.float32)
    df_m["v20_true_coast"] = true_coast_v20.astype(np.float32)
    df_m["v20_sub_clean"] = sub_clean_v2.astype(np.float32)
    df_m["v20_farm_mix"] = farm_mix.astype(np.float32)
    df_m["v20_volc_terrain"] = volc_terrain.astype(np.float32)
    df_m["v20_volc_pure"] = volc_pure.astype(np.float32)
    df_m["v20_meadow_trees"] = meadow_trees.astype(np.float32)
    volc_pure_v21 = (
        np.power(np.maximum(volc_terrain, 0.0), 0.70)
        * (df_m["v7_ash_true"].to_numpy() + 0.25 * df_m["chg_mud"].to_numpy())
        * np.exp(-3.5 * df_m["r45_v7_pre_meadow"].to_numpy())
        * np.exp(-6.5 * farm_base)
        * np.exp(-3.0 * np.maximum(df_m["chg_d_exg"].to_numpy(), 0.0))
    )
    df_m["v21_volc_pure"] = volc_pure_v21.astype(np.float32)
    return df_m


def smooth_probs(P: np.ndarray, T_mat: csr_matrix, gamma: float = 0.35, steps: int = 1) -> np.ndarray:
    \"\"\"Difusi probabilitas simetris pada graf situs top-16 S^4 Pure_GrayCLAHE_3Arch.\"\"\"
    cur = P.astype(np.float32).copy()
    for _ in range(steps):
        cur = (1.0 - gamma) * cur + gamma * (T_mat @ cur)
    cur = np.clip(cur, 1e-6, 1.0)
    return cur / cur.sum(axis=1, keepdims=True)


def build_view_matrices(df_m: pd.DataFrame, view_a_cols: list[str], s_npz, v_npz, l_npz, c_npz):
    \"\"\"Susun View B (pure foundation DINOv3+ChangeOS), View A tabular fisika, dan LADI/RESISC45 terurut sesuai Id.\"\"\"
    id_order = df_m["Id"].astype(str).to_numpy()
    def _align(npz_obj, key):
        arr = npz_obj[key].astype(np.float32)
        n_ids = npz_obj["ids"].astype(str)
        if np.array_equal(n_ids, id_order):
            return arr
        idx_map = {k: i for i, k in enumerate(n_ids)}
        return arr[[idx_map[k] for k in id_order]]

    X_view_b_raw = np.hstack([
        0.35 * l2n(_align(s_npz, "rot_g0") + _align(s_npz, "rot_g1")),
        0.25 * l2n(_align(v_npz, "vb_rot_g0") + _align(v_npz, "vb_rot_g1")),
        0.20 * l2n(_align(v_npz, "cx_g0") + _align(v_npz, "cx_g1")),
        0.15 * l2n(_align(s_npz, "gry_pre") + _align(s_npz, "gry_post")),
        0.20 * l2n(_align(s_npz, "gry_topchg")),
        0.15 * l2n(_align(s_npz, "rgb_topchg")),
        0.15 * l2n(_align(c_npz, "dec_dmg")),
        0.10 * l2n(_align(c_npz, "dec_all")),
    ]).astype(np.float32)
    X_view_a_tab = df_m[view_a_cols].to_numpy(np.float32)
    X_lad_r45 = np.hstack([
        l2n(_align(l_npz, "ladi_pre")),
        l2n(_align(l_npz, "ladi_post")),
        0.7 * l2n(_align(l_npz, "ladi_diff")),
        l2n(_align(v_npz, "r45_e0")),
        l2n(_align(v_npz, "r45_e1")),
    ]).astype(np.float32)
    return X_view_b_raw, X_view_a_tab, X_lad_r45"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## Bagian 2: Kode Pelatihan Lengkap (`if RUN_TRAINING:`)

Blok berikut memuat seluruh fungsi pembangunan jangkar kanonik murni (`build_v20_anchors`), pembangunan matriks graf situs (`build_site_transition`), pelatihan PyTorch `CosineResMLP`, *Zero-Overlap Cross-View Co-Training* 2 putaran, pelatihan 6 famili model pada 5-Fold `StratifiedGroupKFold`, *Nested Meta-LogReg Stacking*, dan ekspor bobot portabel. Saat `RUN_TRAINING = False` (default), blok ini dilewati agar inferensi langsung memakai bobot di `./models/v7_champ_v22/`."""
    ))

    stage_a_sources = load_stage_a_colab_cells()
    cells.append(nbf.v4.new_markdown_cell(
        """### Lampiran Kode Ekstraksi Stage-A Pure-Vision GPU (`if RUN_GPU_STAGE_A:`)

Sel di bawah berisi implementasi penuh ekstraksi visual Stage-A yang dijalankan pada GPU (`clean_image_v2`, registrasi geometris 12-kondisi `LoFTR`, *token-masked* `DINOv3 SAT-493M`, `DINOv3 ViT-B/16` & `ConvNeXt-B` 4-rotasi, `ChangeOS-SwinT xView2`, `MITLL/LADI-v2-Large`, `ConvNeXt-RESISC45`, serta `SegFormer`). Saat `RUN_GPU_STAGE_A = False` (default), sel ini dilewati otomatis."""
    ))
    stage_a_code = "if RUN_GPU_STAGE_A:\n" + "\n\n".join(textwrap.indent(src, "    ") for src in stage_a_sources)
    cells.append(nbf.v4.new_code_cell(stage_a_code))

    cells.append(nbf.v4.new_code_cell(
        """def train_resmlp_fold(X_tr: np.ndarray, P_tr: np.ndarray, w_tr: np.ndarray, X_va: np.ndarray, seed: int, epochs: int = 65):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = CosineResMLP(X_tr.shape[1], hid=192, n_cls=6, drop=0.35)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1.8e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.from_numpy(X_tr.astype(np.float32))
    pt = torch.from_numpy(P_tr.astype(np.float32))
    wt = torch.from_numpy((w_tr / max(w_tr.mean(), 1e-6)).astype(np.float32))
    xv = torch.from_numpy(X_va.astype(np.float32))

    c_mass = pt.sum(dim=0).clamp(min=10.0)
    cls_w = ((c_mass.mean() / c_mass) ** 0.45).clamp(0.70, 1.50)

    bs, n = 128, len(X_tr)
    best_loss, best_state = 1e9, None
    for ep in range(epochs):
        mdl.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            logp = F.log_softmax(mdl(xt[idx]), dim=1)
            kl = -(pt[idx] * cls_w[None, :] * logp).sum(dim=1)
            loss = (kl * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= epochs - 15 and ep % 5 == 0:
            mdl.eval()
            with torch.no_grad():
                tr_l = float((-(pt * F.log_softmax(mdl(xt), dim=1)).sum(dim=1) * wt).mean())
                if tr_l < best_loss:
                    best_loss = tr_l
                    best_state = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}

    if best_state is not None:
        mdl.load_state_dict(best_state)
    mdl.eval()
    with torch.no_grad():
        p_va = torch.softmax(mdl(xv), dim=1).numpy().astype(np.float32)
    return p_va, {k: v.cpu() for k, v in mdl.state_dict().items()}


def compute_sample_class_weights(y: np.ndarray, power: float = 0.45) -> dict[int, float]:
    counts = np.bincount(y, minlength=6).astype(np.float32)
    cw = (counts.mean() / np.maximum(counts, 10.0)) ** power
    return {c: float(cw[c]) for c in range(6)}


def build_v20_anchors(df_m: pd.DataFrame, cln: pd.DataFrame):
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
        2.45 * zc("volc_pure") + 1.15 * zc("volc_ter") + 0.80 * zc("ash_true") + 0.25 * zc("mud") - 0.45 * zc("dGrd")
        - 1.35 * zc("meadow_tr") - 2.35 * np.maximum(zc("farm_mix"), 0) - 0.95 * np.maximum(zc("bldg"), 0)
        - 0.85 * np.maximum(flood_idx, 0) - 0.75 * np.maximum(zc("true_coast"), 0) - 0.85 * np.maximum(zc("char_dry"), 0) - 0.45 * np.maximum(zc("l_deb"), 0)
    )
    sc_df["Explosion"] = (
        1.75 * zc("blast_true") + 1.25 * zc("ind_ultra") + 0.85 * zc("blast_rad") + 0.50 * zc("fn_postB") + 0.40 * zc("l_bldg_min") + 0.30 * zc("cos_hits")
        - 1.55 * np.maximum(wui_idx, 0) - 1.15 * np.maximum(zc("bldg_van"), 0) - 1.45 * np.maximum(zc("r45_res"), 0)
        - 2.10 * np.maximum(zc("true_coast"), 0) - 0.85 * np.maximum(zc("sub_clean"), 0) - 0.70 * np.maximum(flood_idx, 0) - 0.45 * np.maximum(zc("volc_pure"), 0)
    )

    sc_arr = sc_df[list(TARGET_CLASSES)].to_numpy()
    s_sorted = np.sort(sc_arr, axis=1)
    margin_k = s_sorted[:, -1] - s_sorted[:, -2]
    pred_k = sc_arr.argmax(axis=1)
    top_sc = sc_arr.max(axis=1)
    ex = np.exp((sc_arr - sc_arr.max(1, keepdims=True)) / 0.80)
    k_probs = ex / ex.sum(1, keepdims=True)

    anchor_k = np.zeros(65, dtype=bool)
    cap_map = {0: 360, 1: 310, 2: 330, 3: 240, 4: 240, 5: 190}
    for c in range(6):
        min_top = -1.20 if c == 3 else 0.30
        c_ks = sorted(
            [
                k for k in range(65)
                if pred_k[k] == c and margin_k[k] >= 0.70 and top_sc[k] >= min_top and (c != 0 or cdf.loc[k, "bldg"] >= 0.10)
            ],
            key=lambda kk: -top_sc[kk] - 0.5 * margin_k[kk],
        )
        tot = 0
        for kk in c_ks:
            if tot >= cap_map[c]:
                break
            anchor_k[kk] = True
            tot += int(cdf.loc[kk, "n"])
    return k_probs[cl65], anchor_k[cl65]


def build_site_transition(man: dict, n: int = 3180) -> csr_matrix:
    idx = man["S_gray_top32_idx"][:, -16:]
    val = np.maximum(man["S_gray_top32_val"][:, -16:], 0.0) ** 4.0
    rows = np.repeat(np.arange(n), 16)
    cols = idx.reshape(-1)
    vals = val.reshape(-1)
    W = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    W = 0.7 * W.minimum(W.T) + 0.3 * 0.5 * (W + W.T)
    rs = np.asarray(W.sum(axis=1)).ravel() + 1e-8
    return csr_matrix(W.multiply(1.0 / rs[:, None]))


if RUN_TRAINING:
    t0 = time.time()
    seed_everything(SEED)
    V20_DIR.mkdir(parents=True, exist_ok=True)
    df_m = pl.read_parquet(CACHE_DIR / "features_v7_master.parquet").to_pandas()
    cln = pl.read_parquet(CACHE_DIR / "clean_stats_v7.parquet").to_pandas()
    man = np.load(CACHE_DIR / "v7_clean_manifold.npz", allow_pickle=True)
    s_npz = np.load(CACHE_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
    v_npz = np.load(CACHE_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)
    l_npz = np.load(CACHE_DIR / "ladi_v2_embs_v7.npz", allow_pickle=True)
    c_npz = np.load(CACHE_DIR / "xview2_changeos_embs_v7.npz", allow_pickle=True)

    df_m = add_v20_physics_cols(df_m)
    folds = df_m["fold"].to_numpy(np.int32)
    N = len(df_m)

    P_va_soft, anchor_m = build_v20_anchors(df_m, cln)
    y_va = P_va_soft.argmax(axis=1)

    drop_cols = {"Id", "fold", "cl_k30", "cl_k55", "cl_k65", "v7_reg_ok", "v7_cmax", "v7_vis_w"}
    view_a_cols = [c for c in df_m.columns if c not in drop_cols and not c.startswith(("v7_sat", "v7_vitb", "v7_cnx"))]
    X_view_b_raw, X_view_a_tab, X_lad_r45 = build_view_matrices(df_m, view_a_cols, s_npz, v_npz, l_npz, c_npz)
    T_site = build_site_transition(man, n=N)

    oof_b_r1 = np.zeros((N, 6), dtype=np.float32)
    oof_a_r1 = np.zeros((N, 6), dtype=np.float32)
    for f in range(5):
        tr = (folds != f) & anchor_m
        va = folds == f
        cw_r1 = compute_sample_class_weights(y_va[tr], power=0.38)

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

    p_b_sm = smooth_probs(oof_b_r1, T_site, gamma=0.35, steps=1)
    p_a_sm = smooth_probs(oof_a_r1, T_site, gamma=0.30, steps=1)
    p_cons = np.sqrt(np.clip(p_b_sm * p_a_sm, 1e-8, 1.0))
    p_cons /= p_cons.sum(1, keepdims=True)
    agree_non_anchor = (~anchor_m) & (p_b_sm.argmax(1) == p_a_sm.argmax(1)) & (p_cons.max(1) >= 0.42)
    r2_mask = anchor_m | agree_non_anchor
    y_r2 = np.where(anchor_m, y_va, p_cons.argmax(1))
    P_r2_soft = np.where(anchor_m[:, None], 0.72 * P_va_soft + 0.28 * p_cons, p_cons)
    w_r2 = np.where(anchor_m, 1.0, np.clip(p_cons.max(1), 0.40, 0.90)).astype(np.float32)

    (V20_DIR / "meta.json").write_text(json.dumps({"view_a_cols": view_a_cols, "cls_list": list(TARGET_CLASSES), "gamma": 0.35, "steps": 1}, indent=2))
    np.savez_compressed(V20_DIR / "transition_site_top16.npz", indices=T_site.indices, indptr=T_site.indptr, data=T_site.data, shape=np.array(T_site.shape))

    oof_models = {nm: np.zeros((N, 6), dtype=np.float32) for nm in ["M1_DINO_LogReg", "M2_Joint_ResMLP", "M3_LGBM_Leaf", "M4_LGBM_ET", "M5_XGB_Hist", "M6_CatBoost"]}
    for f in range(5):
        tr = (folds != f) & r2_mask
        va = folds == f
        cw_dict = compute_sample_class_weights(y_r2[tr], power=0.38)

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
            V20_DIR / f"transforms_fold{f}.npz",
            pca_b_mean=pca_b.mean_.astype(np.float32), pca_b_comp=pca_b.components_.astype(np.float32),
            pca_lr_mean=pca_lr.mean_.astype(np.float32), pca_lr_comp=pca_lr.components_.astype(np.float32),
            sc_b_mean=sc_b.mean_.astype(np.float32), sc_b_scale=sc_b.scale_.astype(np.float32),
            m1_coef=m1.coef_.astype(np.float32), m1_int=m1.intercept_.astype(np.float32),
            sc_j_mean=sc_j.mean_.astype(np.float32), sc_j_scale=sc_j.scale_.astype(np.float32),
        )

        p_m2, st_m2 = train_resmlp_fold(Xj_tr_s, P_r2_soft[tr], w_r2[tr], Xj_va_s, seed=SEED + f, epochs=65)
        oof_models["M2_Joint_ResMLP"][va] = p_m2
        torch.save(st_m2, V20_DIR / f"m2_resmlp_fold{f}.pt")

        sw_tr = w_r2[tr] * np.array([cw_dict[c] for c in y_r2[tr]], dtype=np.float32)
        m3 = lgb.LGBMClassifier(n_estimators=280, learning_rate=0.035, num_leaves=15, subsample=0.80, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.0, min_child_samples=20, random_state=SEED + f, verbose=-1, n_jobs=8)
        m3.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M3_LGBM_Leaf"][va] = m3.predict_proba(Xj_va_raw)
        m3.booster_.save_model(str(V20_DIR / f"m3_lgb_leaf_fold{f}.txt"))

        m4 = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.035, num_leaves=19, extra_trees=True, subsample=0.80, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.5, min_child_samples=20, random_state=SEED + 100 + f, verbose=-1, n_jobs=8)
        m4.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M4_LGBM_ET"][va] = m4.predict_proba(Xj_va_raw)
        m4.booster_.save_model(str(V20_DIR / f"m4_lgb_et_fold{f}.txt"))

        m5 = xgb.XGBClassifier(n_estimators=260, learning_rate=0.035, max_depth=4, tree_method="hist", max_bin=128, subsample=0.80, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=2.5, random_state=SEED + f, eval_metric="mlogloss", n_jobs=8)
        m5.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M5_XGB_Hist"][va] = m5.predict_proba(Xj_va_raw)
        m5.save_model(str(V20_DIR / f"m5_xgb_fold{f}.json"))

        m6 = cb.CatBoostClassifier(iterations=320, learning_rate=0.05, depth=5, border_count=64, rsm=0.45, l2_leaf_reg=6.0, random_seed=SEED + f, verbose=0, thread_count=8)
        m6.fit(Xj_tr_raw, y_r2[tr], sample_weight=sw_tr)
        oof_models["M6_CatBoost"][va] = m6.predict_proba(Xj_va_raw)
        m6.save_model(str(V20_DIR / f"m6_cat_fold{f}.cbm"))

    m_names = list(oof_models.keys())
    W_ens = {"M1_DINO_LogReg": 0.14, "M2_Joint_ResMLP": 0.22, "M3_LGBM_Leaf": 0.16, "M4_LGBM_ET": 0.16, "M5_XGB_Hist": 0.16, "M6_CatBoost": 0.16}
    X_meta = np.hstack([np.log(np.clip(oof_models[nm], 1e-5, 1.0)) for nm in m_names]).astype(np.float32)
    meta_coefs, meta_ints = [], []
    for f in range(5):
        tr = (folds != f) & r2_mask
        cw_meta = compute_sample_class_weights(y_r2[tr], power=0.38)
        mc = LogisticRegression(C=0.25, max_iter=1000, class_weight=cw_meta, random_state=SEED)
        mc.fit(X_meta[tr], y_r2[tr], sample_weight=w_r2[tr])
        meta_coefs.append(mc.coef_.astype(np.float32))
        meta_ints.append(mc.intercept_.astype(np.float32))
    np.savez_compressed(
        V20_DIR / "ensemble_config.npz",
        m_names=np.array(m_names),
        w_ens=np.array([W_ens[nm] for nm in m_names], dtype=np.float32),
        meta_coefs=np.stack(meta_coefs),
        meta_ints=np.stack(meta_ints),
    )
    print(f"[TRAINING COMPLETE] Model & transform portabel tersimpan ke {V20_DIR} ({time.time()-t0:.1f}s)")
else:
    print("[SKIP TRAINING] RUN_TRAINING=False -> lanjut memuat bobot portabel di ./models/v7_champ_v22/")"""
    ))

    cells.append(nbf.v4.new_markdown_cell(
        """## Bagian 3: Inferensi Mandiri (`RUN_TRAINING = False`), Sanity Check & Ekspor `submission.csv`

Sel berikut memuat bobot terlatih portabel dari `./models/v7_champ_v22/` + deskriptor Stage-A, memverifikasi integritas indeks & *Id alignment*, menghitung prediksi 6 famili lintas 5-fold + Meta Stacking + `S^4` Site-Graph Diffusion, memvalidasi kepatuhan terhadap `sample_submission.csv`, dan menyimpan `./submission.csv`."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """t_inf = time.time()
seed_everything(SEED)

meta = json.loads((V20_DIR / "meta.json").read_text())
cls_list = list(meta["cls_list"])
view_a_cols = list(meta["view_a_cols"])
gamma = float(meta["gamma"])
steps = int(meta["steps"])

df_m = pl.read_parquet(CACHE_DIR / "features_v7_master.parquet").to_pandas()
df_m = add_v20_physics_cols(df_m)
s_npz = np.load(CACHE_DIR / "sat493m_v7_clean_embs.npz", allow_pickle=True)
v_npz = np.load(CACHE_DIR / "vitb_resisc45_v7.npz", allow_pickle=True)
l_npz = np.load(CACHE_DIR / "ladi_v2_embs_v7.npz", allow_pickle=True)
c_npz = np.load(CACHE_DIR / "xview2_changeos_embs_v7.npz", allow_pickle=True)

X_view_b_raw, X_view_a_tab, X_lad_r45 = build_view_matrices(df_m, view_a_cols, s_npz, v_npz, l_npz, c_npz)
cache_ids = df_m["Id"].astype(str).to_numpy()
folds = df_m["fold"].to_numpy(np.int32)
N = len(cache_ids)

oof_r = {nm: np.zeros((N, 6), dtype=np.float32) for nm in ["M1_DINO_LogReg", "M2_Joint_ResMLP", "M3_LGBM_Leaf", "M4_LGBM_ET", "M5_XGB_Hist", "M6_CatBoost"]}
for f in range(5):
    va = folds == f
    tr_z = np.load(V20_DIR / f"transforms_fold{f}.npz")
    Xb_va = (X_view_b_raw[va] - tr_z["pca_b_mean"]) @ tr_z["pca_b_comp"].T
    Xlr_va = (X_lad_r45[va] - tr_z["pca_lr_mean"]) @ tr_z["pca_lr_comp"].T
    Xb_va_s = (Xb_va - tr_z["sc_b_mean"]) / tr_z["sc_b_scale"]

    oof_r["M1_DINO_LogReg"][va] = softmax(Xb_va_s @ tr_z["m1_coef"].T + tr_z["m1_int"], axis=1)

    Xj_va_raw = np.hstack([Xb_va, Xlr_va, X_view_a_tab[va]])
    Xj_va_s = np.clip((Xj_va_raw - tr_z["sc_j_mean"]) / tr_z["sc_j_scale"], -6.0, 6.0)
    mlp = CosineResMLP(Xj_va_s.shape[1], hid=192, n_cls=6, drop=0.35)
    mlp.load_state_dict(torch.load(V20_DIR / f"m2_resmlp_fold{f}.pt", map_location="cpu"))
    mlp.eval()
    with torch.no_grad():
        oof_r["M2_Joint_ResMLP"][va] = torch.softmax(mlp(torch.from_numpy(Xj_va_s.astype(np.float32))), dim=1).numpy()

    oof_r["M3_LGBM_Leaf"][va] = lgb.Booster(model_file=str(V20_DIR / f"m3_lgb_leaf_fold{f}.txt")).predict(Xj_va_raw)
    oof_r["M4_LGBM_ET"][va] = lgb.Booster(model_file=str(V20_DIR / f"m4_lgb_et_fold{f}.txt")).predict(Xj_va_raw)

    m5 = xgb.XGBClassifier()
    m5.load_model(str(V20_DIR / f"m5_xgb_fold{f}.json"))
    oof_r["M5_XGB_Hist"][va] = m5.predict_proba(Xj_va_raw)

    m6 = cb.CatBoostClassifier()
    m6.load_model(str(V20_DIR / f"m6_cat_fold{f}.cbm"))
    oof_r["M6_CatBoost"][va] = m6.predict_proba(Xj_va_raw)

ec = np.load(V20_DIR / "ensemble_config.npz", allow_pickle=True)
m_names = list(ec["m_names"])
w_ens = ec["w_ens"]
P_blend = sum(w * oof_r[nm] for w, nm in zip(w_ens, m_names))
P_blend /= P_blend.sum(axis=1, keepdims=True)

X_meta = np.hstack([np.log(np.clip(oof_r[nm], 1e-5, 1.0)) for nm in m_names]).astype(np.float32)
P_meta = np.zeros((N, 6), dtype=np.float32)
for f in range(5):
    va = folds == f
    P_meta[va] = softmax(X_meta[va] @ ec["meta_coefs"][f].T + ec["meta_ints"][f], axis=1)

P_raw = 0.50 * P_blend + 0.50 * P_meta
P_raw /= P_raw.sum(axis=1, keepdims=True)
ts_z = np.load(V20_DIR / "transition_site_top16.npz")
T_site = csr_matrix((ts_z["data"], ts_z["indices"], ts_z["indptr"]), shape=tuple(ts_z["shape"]))
P_champ = smooth_probs(P_raw, T_site, gamma=gamma, steps=steps)

id_to_pred = {cid: cls_list[int(pi)] for cid, pi in zip(cache_ids, P_champ.argmax(1))}

if DATA_DIR is not None:
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = pd.DataFrame({
        sample_sub.columns[0]: sample_sub.iloc[:, 0],
        "Phenomenon": [id_to_pred[str(x)] for x in sample_sub.iloc[:, 0]],
    })
    assert len(sub) == len(sample_sub), "Row count mismatch!"
    assert list(sub.columns) == list(sample_sub.columns), "Column mismatch!"
    assert (sub.iloc[:, 0].values == sample_sub.iloc[:, 0].values).all(), "ID alignment mismatch!"
else:
    sub = pd.DataFrame({"Id": cache_ids, "Phenomenon": [id_to_pred[str(x)] for x in cache_ids]})

assert not sub.isna().any().any(), "NaN detected!"
assert set(sub["Phenomenon"].unique()).issubset(set(TARGET_CLASSES)), "Invalid class label!"
sub.to_csv(OUT_CSV, index=False)

vc = sub["Phenomenon"].value_counts().to_dict()
print(f"[INFERENCE SUCCESS] Wrote {OUT_CSV} ({len(sub)} rows) in {time.time() - t_inf:.2f}s")
print("Class distribution:", {c: int(vc.get(c, 0)) for c in TARGET_CLASSES})"""
    ))

    return cells


def main() -> None:
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    deliv_models = DELIV_DIR / "models"
    if (deliv_models / "v7_champ_v20").exists():
        shutil.rmtree(deliv_models / "v7_champ_v20")
    deliv_v22 = deliv_models / "v7_champ_v22"
    deliv_cache = deliv_models / "v7_stage_a_cache"

    if deliv_v22.exists():
        shutil.rmtree(deliv_v22)
    shutil.copytree(V22_MODEL_DIR, deliv_v22)
    shutil.copy2(V7_DIR / "pretrained_manifest_v7.json", deliv_v22 / "pretrained_manifest_v7.json")

    deliv_cache.mkdir(parents=True, exist_ok=True)
    cache_files = [
        ARTIFACTS_DIR / "features_v7_master.parquet",
        V7_DIR / "clean_stats_v7.parquet",
        V7_DIR / "sat493m_v7_clean_embs.npz",
        V7_DIR / "vitb_resisc45_v7.npz",
        V7_DIR / "ladi_v2_embs_v7.npz",
        V7_DIR / "xview2_changeos_embs_v7.npz",
        ARTIFACTS_DIR / "v7_clean_manifold.npz",
        ARTIFACTS_DIR / "folds.parquet",
    ]
    for src_f in cache_files:
        shutil.copy2(src_f, deliv_cache / src_f.name)

    pkgs = ["numpy", "pandas", "polars", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "scipy", "Pillow"]
    req_lines = [f"{p}=={md.version(p).split('+')[0]}" for p in pkgs]
    (DELIV_DIR / "requirements.txt").write_text("\n".join(req_lines) + "\n")

    readme = """# Datavidia Arkavidia 11.0 — Task 2: World Phenomena (Tim EnteYakin?)

Paket *standalone* (*self-contained*) resmi yang berisi seluruh model portabel, fitur Stage-A bebas-kebocoran, daftar dependensi, dan notebook mandiri.

## Isi Direktori
- `EnteYakin_Task2_Notebook.ipynb`: Notebook utama (*self-contained*, tanpa ketergantungan modul eksternal).
- `models/v7_champ_v22/`: Bobot terlatih portabel 5-Fold untuk **6 famili model heterogen** (`M1_DINO_LogReg`, `M2_Joint_ResMLP` `.pt`, `M3_LGBM_Leaf` `.txt`, `M4_LGBM_ET` `.txt`, `M5_XGB_Hist` `.json`, `M6_CatBoost` `.cbm`), konfigurasi ensemble (`ensemble_config.npz`), matriks graf situs (`transition_site_top16.npz`), transformasi PCA/Scaler (`transforms_fold0..4.npz`), dan `pretrained_manifest_v7.json`.
- `models/v7_stage_a_cache/`: Fitur tervalidasi bebas-kebocoran & embedding Stage-A untuk inferensi CPU cepat tanpa GPU.
- `requirements.txt`: Versi paket teruji pada Python `3.12.8`.

## Cara Verifikasi Reproduksibilitas (`RUN_TRAINING = False`)
1. Pastikan dataset Kaggle (`./data/sample_submission.csv`) dan folder `./models/` tersedia.
2. Buka `EnteYakin_Task2_Notebook.ipynb` (biarkan default `RUN_TRAINING = False`, `SEED = 42`).
3. Jalankan **Kernel -> Restart & Run All**.
4. Notebook akan selesai dalam `< 15 detik` di CPU biasa dan menulis `./submission.csv` yang **100% identik (`0` baris berbeda)** dengan submisi final Kaggle.

## Kepatuhan Aturan Penuh
- **Pure-Vision Only**: Seluruh ekstraksi visual memakai bobot publik pure-vision (DINOv3 SAT-493M, DINOv3 ViT-B/16, DINOv3 ConvNeXt-Base, RESISC45 ConvNeXt-Base, ChangeOS SwinT xView2, MITLL LADI-v2-Large, LoveDA/FloodNet/RescueNet SegFormer, Kornia LoFTR). **0%** LLM, VLM, text prompt (CLIP/SigLIP/SAM), AutoML, data berlabel eksternal, maupun hardcode label per-sampel.
"""
    (DELIV_DIR / "README_PANITIA.md").write_text(readme)

    nb = nbf.v4.new_notebook(cells=build_notebook_cells())
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    _, nb = normalize(nb)
    nb_path = DELIV_DIR / "EnteYakin_Task2_Notebook.ipynb"
    nbf.write(nb, nb_path)
    print(f"[PACKAGED DELIVERABLE] -> {DELIV_DIR}")
    os.system(f"du -sh {DELIV_DIR} {deliv_v22} {deliv_cache}")


if __name__ == "__main__":
    main()
