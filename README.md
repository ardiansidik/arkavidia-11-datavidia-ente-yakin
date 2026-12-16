<div align="center">
  <h1>Datavidia Arkavidia 11.0 (HMIF ITB)</h1>
  <p><strong>End-to-End Machine Learning Solutions — Team EnteYakin?</strong></p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" height="20" />
    <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" height="20" />
    <img src="https://img.shields.io/badge/GBDT-LightGBM%20%C2%B7%20XGBoost%20%C2%B7%20CatBoost-2E8B57" alt="GBDT" height="20" />
    <img src="https://img.shields.io/badge/Deterministic-SEED%20%3D%2042-0A66C2" alt="SEED=42" height="20" />
    <img src="https://img.shields.io/badge/IEEE%20Papers-2%20PDFs-B31B1B" alt="IEEE Papers" height="20" />
  </p>
  <p>
    <a href="#results-overview">Results Overview</a> ·
    <a href="#task-1">Task 1</a> ·
    <a href="#task-2">Task 2</a> ·
    <a href="#task-3">Task 3</a> ·
    <a href="#task-4">Task 4</a> ·
    <a href="#technical-papers">Technical Papers</a> ·
    <a href="#repository-structure">Repository Structure</a> ·
    <a href="#reproducibility">Reproducibility</a>
  </p>
</div>

---

This repository showcases our end-to-end machine learning engineering across **4 diverse qualification tasks** at **Datavidia Arkavidia 11.0 (HMIF ITB)**—spanning **Tabular Logistics**, **Unsupervised Pure-Vision Remote Sensing**, **Bidirectional Sequence Transformers**, and **Corrupted-Image Panoptic Segmentation**.

Every solution was built from first principles with **100% deterministic seeding (`SEED = 42`)**, strict **leak-free out-of-fold validation**, **zero AutoML frameworks**, and **zero LLM/VLM target prediction**.

---

<a id="results-overview"></a>
## Results Overview

| Task | Problem | Metric | Local CV | Public LB | Gain | Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **[Task 1](#task-1)** | Shipment Logistics (Tabular) | Macro F1 | **0.62446** | **0.60574** | +0.46667 | [Open](task_1/notebooks/EnteYakin_Task1_Notebook.ipynb) |
| **[Task 2](#task-2)** | World Phenomena (Satellite) | Macro F1 | **0.8921**\* | **0.24359** | +0.11728 | [Open](task_2/notebooks/EnteYakin_Task2_Notebook.ipynb) |
| **[Task 3](#task-3)** | State-Machine Sequences | Acc@2 | **0.60300** | **0.62624** | +0.07234 | [Open](task_3/notebooks/EnteYakin_Task3_Notebook.ipynb) |
| **[Task 4](#task-4)** | Blind Panoptic Segmentation | PQ | **0.47364** | **0.31850** | +0.04415 | [Open](task_4/notebooks/EnteYakin_Task4_Notebook.ipynb) |

<sub>*Task 1–4 local scores report Nested OOF Macro F1, 5-fold AnchorF1 consistency (unsupervised; empty-field rejection 96.6%), Fold-0 Blend Acc@2 (Nested 0.59200), and Dual-Track Combined PQ (Clean 0.53995 / Corr 0.44522). Gains are measured against each task's compliant baseline/anchor.*</sub>

---

<a id="task-1"></a>
## Task 1 — Shipment Logistics Classification

> **0.62446 Nested OOF Macro F1** (`±0.00088`, LogLoss `0.78605`) · **0.60574 Public LB** (`+0.46667` vs `0.15779` baseline) · **100% Deterministic Repro** (`0` diff rows)  
> [`Standalone Notebook`](task_1/notebooks/EnteYakin_Task1_Notebook.ipynb) · [`Source Code`](task_1/src/) · [`Technical Paper (PDF)`](writeups/WriteUp_1_Task1_Task2.pdf)

- **Challenge**: Predict 7 imbalanced shipment handling outcomes (`12.58×` class imbalance) across relational shipping, scan, routing, and billing tables where `11.42%` of test customers are unseen during training.
- **Engineering Solution**: Engineered 272 strictly in-fold relational and nested out-of-fold entity features under composite `StratifiedKFold(status + ship_month)`. Blended 4 genuinely diverse model families (`LightGBM`, `LightGBM ExtraTrees`, `XGBoost`, `CatBoost`, and `PyTorch Tabular ResNet-MLP`) in log-odds space with power temperature calibration ($\alpha = 0.85$) and nested OOF F1 class multipliers, while deliberately dropping leaky within-split shortcuts (`E20a`, `E27`) caught by single-change LB probes.
- **Verified Impact**: Improved Nested OOF Macro F1 from `0.15779` to **`0.62446`**, lowered OOF LogLoss to **`0.78605`**, and validated monotonic Public LB progression up to **`0.60574`**.

| Controlled CV vs Public LB Ablation (E01 → E12 vs Leaky E20a/E27) | Minority-Class F1 Gains & Champion Confusion Matrix |
| :---: | :---: |
| ![Task 1 Ablation](writeups/figures/task_1/fig2_task1_ablation_cv_lb.png) | ![Task 1 Per-Class F1](writeups/figures/task_1/fig4_task1_perclass_f1_confusion.png) |

<details>
<summary><strong>Explore Task 1 Diagnostics:</strong> Class Imbalance, Entity Overlap & 4-Family Model Diversity</summary>

| 12.58× Class Imbalance & Unseen Test Entities (11.42%) | OOF Prediction Correlation Matrix Across 4 Model Families |
| :---: | :---: |
| ![Task 1 EDA](writeups/figures/task_1/fig1_task1_eda_imbalance_overlap.png) | ![Task 1 Model Diversity](writeups/figures/task_1/fig3_task1_model_diversity_corr.png) |

</details>

---

<a id="task-2"></a>
## Task 2 — World Phenomena Classification (Unsupervised Pure-Vision)

> **0.24359 Public LB** (`+0.11728` vs `0.12631` baseline) · **0.8921 AnchorF1** · **96.6% Empty-Field False-Positive Rejection** (up from `39.7%`)  
> [`Standalone Notebook`](task_2/notebooks/EnteYakin_Task2_Notebook.ipynb) · [`Colab Extraction`](task_2/notebooks/Colab_Task2_Master_CleanV7.ipynb) · [`Source Code`](task_2/src/) · [`Technical Paper (PDF)`](writeups/WriteUp_1_Task1_Task2.pdf)

- **Challenge**: Categorize 3,180 pre/post-disaster satellite image pairs into 6 disaster classes with zero labeled ground truth, where naive RGB models overfit heavily to post-event clouds (`R² = 0.486`) and monochrome artifacts (`R² = 0.2920`).
- **Engineering Solution**: Decoupled feature extraction into two independent pure-vision paradigms (`DINOv3` + `ConvNeXt` + `ChangeOS` vs `SegFormer` + physical change signals), suppressed color/cloud confounders via Grayscale CLAHE and residual deconfounding (`Monochrome R²: 0.2920 → 0.0027`, `Cloud R²: 0.486 → 0.0063`), and trained a 6-family heterogeneous co-training ensemble (`DINO-LogReg`, `ResMLP`, `LGBM`, `LGBM-ET`, `XGBoost`, `CatBoost`) under 5-fold `StratifiedGroupKFold`, stacked via nested Meta-LogReg and $S^4$ graph diffusion.
- **Verified Impact**: Cut monochrome/cloud leakage by `30×–100×`, lifted empty-field negative rejection from `39.7%` to **`96.6%`**, avoided self-confirmation collapse (`V07: 0.16610`), and drove Public LB from `0.12631` to **`0.24359`**.

| Pre-Event Restoration & LoFTR Alignment Across 6 Disaster Classes | 30×–100× Confounder Suppression & Empty-Field Rejection (96.6%) |
| :---: | :---: |
| ![Task 2 LoFTR](writeups/figures/task_2/fig2_t2_clean_loftr_6classes.png) | ![Task 2 Deconfounding](writeups/figures/task_2/fig3_t2_confounder_and_probes.png) |

<details>
<summary><strong>Explore Task 2 Diagnostics:</strong> Public LB Progression & 6-Family Ensemble Diversity</summary>

| Public LB Progression (V01 → V22) vs Dropped Confirmation Traps | 6-Family Correlation & Consistency F1 Gain (S⁴ Diffusion) |
| :---: | :---: |
| ![Task 2 LB Progression](writeups/figures/task_2/fig1_t2_lb_progression.png) | ![Task 2 Model Diversity](writeups/figures/task_2/fig4_t2_model_diversity_v22.png) |

</details>

---

<a id="task-3"></a>
## Task 3 — Predicting the Impossible (Bidirectional Sequence Encoders)

> **0.62624 Public LB** (`+0.07234` vs `0.55390` compliant anchor) · **0.59200 Nested / 0.60300 Blend CV** · **100% Bidirectional Encoder-Only**  
> [`Standalone Notebook`](task_3/notebooks/EnteYakin_Task3_Notebook.ipynb) · [`Source Code`](task_3/src/) · [`Technical Paper (PDF)`](writeups/WriteUp_2_Task3_Task4.pdf)

- **Challenge**: Predict unseen finite-state cipher transitions (`Acc@2`) under strict competition constraints prohibiting causal decoders, autoregressive generation, and test-time adaptation (`FAQ #1–#19`), including 7 out-of-distribution palindrome test machines.
- **Engineering Solution**: Audited and discarded an early non-compliant causal-decoder track (`E01/E02a`), rebuilding strictly with single-pass bidirectional encoders (`is_causal=False`) enriched by structural and periodic Fourier modular counter features (`mod ≤ 8`). Combined 5 diverse checkpoints across 3 architectural generations (`RoPE Transformer V1`, `Conformer V1`, `Multi-Scale Conformer V2`, and `Packed Coupled Conformer V3` across Folds 0 & 1 with SwiGLU & RMSNorm) using OOF-anchored linear candidate blending.
- **Verified Impact**: Gen-3 `20.78M` (`E4`) beat the `48.30M` Gen-1 Conformer (`E2`) by `+0.0270`, boosted long-sequence accuracy from `31.8%` to **`40.9%`**, and pushed Public LB from `0.55390` to **`0.62624`**.

| Encoder-Only Ablation (E1 → E06 Recovery from E05b) | Parameter Efficiency & Cross-Model Diversity (Oracle 0.6835) |
| :---: | :---: |
| ![Task 3 Ablation](writeups/figures/task_3/fig2_t3_ablation_cv_lb.png) | ![Task 3 Efficiency](writeups/figures/task_3/fig3_t3_efficiency_and_diversity.png) |

<details>
<summary><strong>Explore Task 3 Diagnostics:</strong> Forensic State-Machine EDA & Levenshtein Error Analysis</summary>

| State-Conditioned Agreement & 7 Unseen OOD Palindrome Machines | Sequence-Length Breakdown & Levenshtein Edit-Distance Profile |
| :---: | :---: |
| ![Task 3 EDA](writeups/figures/task_3/fig1_t3_eda_state_and_ood.png) | ![Task 3 Error Analysis](writeups/figures/task_3/fig4_t3_breakdown_and_error_analysis.png) |

</details>

---

<a id="task-4"></a>
## Task 4 — Blind Panoptic Segmentation under Severe Corruptions

> **0.31850 Public LB** (`+0.04415` vs `0.27435` anchor) · **0.47364 Combined PQ** (`Val-Clean 0.53995`, `Val-Corr 0.44522`) · **Halved Test FPs** (`24,721 → 12,869`)  
> [`Standalone Notebook`](task_4/notebooks/EnteYakin_Task4_Notebook.ipynb) · [`Colab T4 Master`](task_4/notebooks/Task4_Colab_T4_Master.ipynb) · [`Source Code`](task_4/src/) · [`Technical Paper (PDF)`](writeups/WriteUp_2_Task3_Task4.pdf)

- **Challenge**: Perform 4-class panoptic segmentation (`Panoptic Quality`) across heavily corrupted test imagery exhibiting EXIF-6 180° flips, polarity inversion, 4-way rotations, color casts, severe RGB noise, and 2×2 collages.
- **Engineering Solution**: Constructed a *Dual-Track* (`0.30 × Val-Clean + 0.70 × Val-Corr`) 5-fold `StratifiedGroupKFold` benchmark mirroring Public/Private weighting. Built a pure-vision restoration pipeline (EXIF-6 correction, 5-fold `ResNet-34` polarity `th=0.84` & orientation `th=0.68` specialists, edge-preserving `Gray-World` + luminance scaling without blurring) paired with `Mask2Former Swin-Large` (`1024px` HFlip TTA, `512px` proposal grid), 2×2 collage quadrant fusion (`w=1.20`), and a `0.65` multi-view consensus penalty.
- **Verified Impact**: Pruned false-positive test segments by nearly half (`61.6 → 32.1` segments/image), lifted Combined PQ from `0.37677` to **`0.47364`**, and raised Public LB from `0.27435` to **`0.31850`**.

| EXIF-6 Fix, Edge-Preserving Restoration, Orientation & Collage Seams | Dual-Track Clean/Corr/LB Progression & False-Positive Pruning |
| :---: | :---: |
| ![Task 4 Visual Pipeline](writeups/figures/task_4/fig2_t4_visual_challenges_and_exif.png) | ![Task 4 Ablation](writeups/figures/task_4/fig3_t4_ablation_cv_lb.png) |

<details>
<summary><strong>Explore Task 4 Diagnostics:</strong> Domain-Shift Audit & SQ/RQ Specialist Consistency</summary>

| Training Segment Distribution (14,639) & 3-Tier Shift Audit | SQ vs RQ Decomposition & 5-Fold Specialist Consistency |
| :---: | :---: |
| ![Task 4 EDA](writeups/figures/task_4/fig1_t4_eda_classes_domain_shift.png) | ![Task 4 SQ RQ](writeups/figures/task_4/fig4_t4_sq_rq_and_specialists.png) |

</details>

---

<a id="technical-papers"></a>
## Technical Papers (IEEE Format)

Full mathematical formulations, leakage audits, rejected-experiment post-mortems, and per-fold validations are documented in our two 2-column IEEE technical reports:

| Report | Coverage | Document |
| :--- | :--- | :--- |
| **Technical Write-Up 1** | Task 1 (Shipment Logistics) & Task 2 (Pure-Vision Satellite) | [`writeups/WriteUp_1_Task1_Task2.pdf`](writeups/WriteUp_1_Task1_Task2.pdf) |
| **Technical Write-Up 2** | Task 3 (Bidirectional Sequence Encoders) & Task 4 (Blind Panoptic Segmentation) | [`writeups/WriteUp_2_Task3_Task4.pdf`](writeups/WriteUp_2_Task3_Task4.pdf) |

---

<a id="repository-structure"></a>
## Repository Structure

```text
.
├── README.md
├── .gitignore
├── shared/                                  # Deterministic seeding, metrics & IO/memory helpers
├── task_1/
│   ├── requirements.txt
│   ├── notebooks/EnteYakin_Task1_Notebook.ipynb
│   └── src/                                 # Relational & entity FE, 4-family training, nested post-proc
├── task_2/
│   ├── requirements.txt
│   ├── notebooks/
│   │   ├── EnteYakin_Task2_Notebook.ipynb   # Standalone deterministic inference notebook
│   │   └── Colab_Task2_Master_CleanV7.ipynb # GPU pure-vision extraction pipeline
│   └── src/                                 # Image cleaning, event discovery, V22 6-family co-training
├── task_3/
│   ├── requirements.txt
│   ├── notebooks/EnteYakin_Task3_Notebook.ipynb
│   └── src/                                 # Forensic EDA, V1–V3 bidirectional encoders, candidate blending
├── task_4/
│   ├── requirements.txt
│   ├── notebooks/
│   │   ├── EnteYakin_Task4_Notebook.ipynb   # Standalone deterministic inference notebook
│   │   └── Task4_Colab_T4_Master.ipynb      # GPU training & T4 verification notebook
│   └── src/                                 # Restoration, polarity/orientation specialists, collage & Mask2Former
└── writeups/
    ├── WriteUp_1_Task1_Task2.pdf            # Official IEEE technical paper (Tasks 1 & 2)
    ├── WriteUp_2_Task3_Task4.pdf            # Official IEEE technical paper (Tasks 3 & 4)
    └── figures/task_{1..4}/*.png            # 16 publication figures embedded in this README & papers
```

---

<a id="reproducibility"></a>
## Reproducibility & Engineering Standards

- **100% Deterministic Seeding**: All training and inference modules call [`shared/seeding.py`](shared/seeding.py) (`SEED = 42`, setting `PYTHONHASHSEED`, `random`, `numpy`, `torch`, and `cudnn.deterministic = True`).
- **Standalone Inference Mode (`RUN_TRAINING = False`)**: Each notebook in `task_<N>/notebooks/EnteYakin_Task<N>_Notebook.ipynb` defaults to `RUN_TRAINING = False` to reproduce exact final submissions directly from saved checkpoints while keeping the full training pipeline embedded for auditability.
- **Zero AutoML & Zero LLM**: Every model, feature transformer, ensemble weight, and threshold optimizer is explicitly implemented using standard ML/DL libraries (`scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `pytorch`, `timm`, `transformers`, `scipy`).
- **Excluded Large Assets**: In line with Kaggle dataset terms and GitHub's `100 MB` file limit, raw datasets (`task_*/data/`), intermediate caches (`task_*/artifacts/`), and serialized model checkpoints (`models/`) are excluded via [`.gitignore`](.gitignore) and archived separately on Google Drive.
