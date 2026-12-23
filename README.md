# Unified AI-Based Anomaly Detection and Decision-Intelligence System for Smartphone Screen Defect Classification and Hardware Anomaly Detection

**Research Repository & Implementation Documentation**

> **Submitted Manuscript Title:** *Unified AI-Based Anomaly Detection and Decision-Intelligence System for Smartphone Screen Defect Classification and Hardware Anomaly Detection*
>
> **Authors:** Dhana Sri Soli¹, Pagidimarri Sreenidhi¹, Prathima Tirumalareddy¹, and S. Kamala Kumari²
>
> ¹ Department of Information Technology, Chaitanya Bharathi Institute of Technology, Hyderabad, India
> ² Department of Computer Science Engineering, Sir C.R. Reddy College of Engineering, Hyderabad, India

---

## Status Summary

| Component | Status | Evidence Basis |
|---|---|---|
| Fine-tuned EfficientNetB0 screen-defect classifier (4 classes) | **Implemented & Evaluated** | Submitted paper Table II / Fig. 2; `new_ml (4).ipynb` cells 180–220 |
| Grad-CAM visual explanation pipeline (`top_conv` layer) | **Implemented (Qualitative)** | Submitted paper Fig. 3; `new_ml (4).ipynb` cells 224–239; `backend/app/engine/models.py` |
| Frozen EfficientNetB0 + StandardScaler + PCA + Ledoit–Wolf Mahalanobis anomaly branch (MVTec AD) | **Implemented & Evaluated (Proxy)** | Submitted paper Table III / Figs. 4–5; `new_ml (4).ipynb` cells 258–297 |
| Spatial anomaly heatmap & post-processing localization | **Implemented (Qualitative)** | Submitted paper Fig. 5; `new_ml (4).ipynb` cells 292–295, 347 |
| Per-category MVTec normality reference export script | **Implemented in Code (Not Yet Evaluated in Paper)** | `new_ml (4).ipynb` STEP 400–403 (cells 363–366) |
| Severity normalization, weighted fusion & refurbishment rules (`Pass`/`Repair`/`Refurbish`/`Replace`) | **Proposed / Heuristic Prototype (Uncalibrated & Unvalidated End-to-End)** | Paper Eqs. (11)–(13), (20); heuristic defaults in `backend/app/engine/` |
| Cross-dataset validation (2-train / 1-test / 3-fold CV) | **Planned Experiment** | Protocol designed; incompatible existing datasets documented below |
| External baseline comparisons (ResNet, PaDiM, PatchCore, etc.) & formal ablations | **Planned Experiment** | Only notebook threshold sweep and mobile training stages are currently executed |
| Full-stack inspection console (FastAPI + React/TypeScript) | **Implemented (Demo Mode Locally; Live Needs External Weights)** | `backend/` (`23 passed, 1 skipped` tests), `frontend/` |

*Note on weights and datasets:* Large trained model binaries (`.keras`, `.pkl`, `.npz`) and raw datasets are stored externally (Google Drive / Kaggle) and are **not** bundled in this local directory. No GitHub repository URL has been created yet; all documentation and asset links use local relative paths for future manual upload.

---

## Table of Contents

1. [Research Overview](#research-overview)
2. [Problem Statement](#problem-statement)
3. [Research Motivation](#research-motivation)
4. [Research Gap and Difference from Existing Work](#research-gap-and-difference-from-existing-work)
5. [Research Novelty and Contributions](#research-novelty-and-contributions)
6. [System Architecture](#system-architecture)
7. [Technical Methodology](#technical-methodology)
8. [Dataset Descriptions](#dataset-descriptions)
9. [Screen-Classification Pipeline](#screen-classification-pipeline)
10. [Industrial Anomaly-Detection Pipeline](#industrial-anomaly-detection-pipeline)
11. [Explainable AI and Grad-CAM](#explainable-ai-and-grad-cam)
12. [Proposed Refurbishment Decision Support](#proposed-refurbishment-decision-support)
13. [Experimental Setup](#experimental-setup)
14. [Experimental Validation and Explainable AI](#experimental-validation-and-explainable-ai)
15. [Results and Comparison with Existing Research](#results-and-comparison-with-existing-research)
16. [Experimental Comparison and Ablation Studies](#experimental-comparison-and-ablation-studies)
17. [Implementation Evidence](#implementation-evidence)
18. [Installation](#installation)
19. [Execution and Reproducibility](#execution-and-reproducibility)
20. [Repository Structure](#repository-structure)
21. [Limitations](#limitations)
22. [Future Work](#future-work)
23. [Research References](#research-references)
24. [Citation Information](#citation-information)
25. [License and Acknowledgements](#license-and-acknowledgements)
26. [Faculty Requirement Audit Checklist](#faculty-requirement-audit-checklist)

---

## Research Overview

This repository documents the methodology, experimental record, evidence artifacts, and software implementation accompanying our submitted six-page IEEE-format manuscript on automated smartphone refurbishment inspection.

The system adopts a **dual-pipeline architecture** centered on EfficientNetB0 [1]:

1. **Supervised Screen-Defect Classification Branch (Implemented):** Fine-tunes EfficientNetB0 on RGB smartphone screen images (224 × 224) across four classes—`Good`, `Oil`, `Scratch`, and `Stain`—and produces Grad-CAM [5] visual explanations from the `top_conv` feature map. On the held-out test split (183 images), the fine-tuned model achieves **94.5% accuracy** (94.54%), **0.790 macro F1**, and **0.947 weighted F1**.
2. **Normality-Based Industrial Anomaly-Detection Branch (Implemented on Proxy Data):** Extracts frozen ImageNet EfficientNetB0 spatial features (7 × 7 × 1280) on the MVTec AD benchmark [2], applies feature-wise standardization, reduces dimensionality from 1280 to **121 PCA components** (~95.01% explained variance) [7], and scores deviations via squared Mahalanobis distance [6] with Ledoit–Wolf shrinkage covariance [19]. At a provisional threshold of **194.47**, the branch achieves **0.842 precision**, **0.462 recall**, **0.597 F1**, **0.614 balanced accuracy**, **0.681 ROC-AUC**, and **0.867 PR-AUC**.
3. **Refurbishment Decision-Support Formulation (Proposed / Uncalibrated Prototype):** Defines severity normalization, weighted branch fusion, and thresholded refurbishment actions (`Pass`, `Repair`, `Refurbish`, `Replace`). While a configurable heuristic prototype exists in `backend/app/engine/`, the mappings, fusion weights, and thresholds **remain uncalibrated and unvalidated end-to-end** against paired smartphone inspections and technician decision-level ground truth.

**Critical Scope Statement:** MVTec AD is used strictly as an **industrial proxy** and does not establish generalization to internal smartphone hardware faults. The two branches are trained and evaluated on **separate, unpaired datasets**, so no end-to-end refurbishment accuracy is claimed.

---

## Problem Statement

Automated inspection in smartphone refurbishment faces three distinct technical challenges:

1. **Heterogeneous Defect Regimes:** Visible screen surface defects (`Oil`, `Scratch`, `Stain`) correspond to recurring, labelable categories amenable to supervised classification, whereas unexpected or unseen hardware abnormalities lack exhaustive defect taxonomies and require normality-based anomaly detection.
2. **Incompatible Output Scales and Semantics:** Supervised classifiers emit categorical Softmax probabilities over predefined classes, whereas normality-based detectors emit unbounded distance scores (e.g., squared Mahalanobis distance) relative to a normal-feature distribution. Combining these outputs naively without calibration introduces scale bias and obscures branch-level failure modes.
3. **Class Imbalance and Reliability Under Uncertainty:** Real refurbishment datasets often suffer from severe class skew (here, only 20 `Good` images versus 400 per defect class, leaving only 3 `Good` images in the test set). Relying solely on aggregate accuracy masks weak minority-class reliability, while high-precision/low-recall anomaly thresholds risk allowing defective devices to pass undetected.

---

## Research Motivation

Manual visual inspection during secondary-market smartphone grading is labor-intensive, subjective, and inconsistent across operators. Deploying purely supervised models addresses known defect types but provides limited visibility into unfamiliar structural deviations; deploying purely unsupervised detectors flags general feature deviations without labeling common screen faults or supporting structured repair workflows.

Preserving **separate, branch-specific inspection evidence and visual explanations** (Grad-CAM attribution maps alongside spatial Mahalanobis deviation maps) allows human engineers to inspect *why* each branch raised a flag before any refurbishment decision is issued, rather than collapsing heterogeneous signals into an opaque binary output.

---

## Research Gap and Difference from Existing Work

Existing literature has thoroughly explored supervised CNN classification, unsupervised industrial anomaly detection, and post-hoc visual explainability. Hybrid systems that pair anomaly maps with supervised stages also exist in the literature (as acknowledged in our manuscript). Consequently, **we do not claim that combining classification and anomaly detection is inherently novel**.

Instead, our research distinction lies in the **application-specific formulation**: keeping distinct defect domains separated during training, retaining heterogeneous branch-specific evidence and explanations, explicitly reporting minority-class and threshold-selection limitations, and formulating a **branch-aware, refurbishment-oriented decision-support structure** (`Pass` / `Repair` / `Refurbish` / `Replace`).

### Detailed Literature Comparison

| Existing approach | Main methodology | Typical task | Limitation | Our research distinction |
|---|---|---|---|---|
| **EfficientNet** (Tan & Le, ICML 2019 [1]) | Compound scaling of depth, width, and resolution | General supervised image classification | Does not independently provide anomaly detection, OOD deviation scoring, or refurbishment action mapping | Used as a shared backbone template across two distinct regimes: fine-tuned for 4-class screen defects and frozen for PCA–Mahalanobis normality modeling |
| **PaDiM** (Defard et al., ICPR 2021 [3]) | Patch-level pretrained CNN embeddings with per-position multivariate Gaussian and Mahalanobis scoring | Unsupervised industrial anomaly detection & localization (MVTec AD) | Per-category covariance fitting requires reference calibration; produces anomaly scores/maps without defect class labels or refurbishment decisions | Uses a lighter frozen EfficientNetB0 + global PCA (1280→121) + Ledoit–Wolf shrinkage pooled formulation as a branch within a dual-pipeline refurbishment design (pooled design trails per-category PaDiM; per-category extension added in code only) |
| **PatchCore** (Roth et al., CVPR 2022 [4]) | Mid-level patch-feature memory bank with coreset subsampling and k-NN distance scoring | High-recall industrial anomaly detection & localization | Memory-bank storage and retrieval overhead; outputs anomaly scores rather than categorized screen-defect labels or cost-aware actions | Trades memory-bank retrieval for compact parametric PCA–Mahalanobis modeling; preserves a separate supervised branch for named screen defects (**no accuracy advantage claimed** without controlled experiments) |
| **CutPaste** (Li et al., CVPR 2021 [12]) | Self-supervised anomaly synthesis via cut-and-paste augmentation with density estimation | Unsupervised defect detection & localization | Synthetic paste artifacts may not reflect realistic surface contamination or subtle physical defects | Evaluates real-world labeled screen defects directly in a supervised branch while using normal-only reference modeling in the anomaly branch |
| **DRAEM** (Zavrtanik et al., ICCV 2021 [13]) | Discriminatively trained reconstructive + discriminative networks with synthetic Perlin-noise anomalies | Surface anomaly detection & pixel-level segmentation | Requires training dedicated reconstruction and segmentation networks per category; synthetic-to-real gap | Avoids training a separate reconstruction network per class; relies on frozen feature statistics for the proxy anomaly branch (pixel-level localization precision not yet benchmarked against ground-truth masks) |
| **CFLOW-AD** (Gudovskiy et al., WACV 2022 [14]) | Conditional normalizing flows over multi-scale pretrained features | Real-time unsupervised anomaly detection & localization | Higher architectural complexity and category-specific density-estimator training; no downstream repair-decision formulation | Simpler parametric Gaussian baseline (PCA + Ledoit–Wolf Mahalanobis) integrated conceptually with a proposed multi-action refurbishment framework |
| **FastFlow** (Yu et al., arXiv preprint 2021 [15]) | 2D normalizing flows operating on 2D visual feature maps | Fast unsupervised anomaly detection & localization | Preprint-status architecture focused purely on industrial AD benchmarks; does not address mobile screen taxonomies or decision fusion | Explicitly retains separate supervised defect categorization and explains predictions via branch-appropriate maps; FastFlow remains a candidate baseline for future evaluation |
| **Grad-CAM** (Selvaraju et al., ICCV 2017 [5]) | Gradient-weighted class activation mapping on final convolutional feature maps | Post-hoc visual explanation for CNN classifiers | Coarse spatial resolution (7 × 7 on EfficientNetB0); does not prove causal reasoning, pixel-level boundaries, or physical defect severity | Applied strictly to the supervised screen branch and paired conceptually with spatial Mahalanobis deviation maps, distinguishing *class-evidence attribution* from *normality deviation* |
| **Smartphone screen-defect inspection** (e.g., FDSNeT / MSD, ICASSP 2022 [20]; SSGD, ICASSP 2023 [21]) | Dedicated real-time semantic segmentation (FDSNeT) or defect detection benchmarks on touch-screen glass | Supervised surface defect segmentation / detection on mobile screens | Focused solely on screen-surface defect labels under controlled industrial illumination; does not incorporate unseen anomaly detection or refurbishment action logic | Extends screen-defect classification (MSD dataset) into a dual-branch inspection paradigm with explicit XAI, severity-normalization formulation, and proposed refurbishment decision rules (**paired real-device validation still required**) |

### What Existing Work Does vs. What Evidence We Still Need

- **Already addressed in literature:** Accurate supervised screen-defect segmentation [20], high-AUROC per-category industrial anomaly detection [3], [4], [13], [14], [23], [24], [25], and gradient-based visual explanations [5].
- **Implemented here:** Dual independent EfficientNetB0 branches (fine-tuned classifier + frozen PCA–Mahalanobis detector), Grad-CAM overlay generation, spatial Mahalanobis maps, and a full-stack inspection prototype implementing heuristic decision logic.
- **What is needed for stronger claims:** Controlled side-by-side benchmarks against ResNet, PaDiM, and PatchCore on identical splits; pixel-level mask metrics (PRO / Pixel-AUROC); per-category MVTec evaluation in the manuscript; and paired real-device smartphone datasets with technician-labeled refurbishment outcomes.

---

## Research Novelty and Contributions

Following academic standards, we separate established literature capabilities from our implemented work, our proposed formulation, and the gaps that remain open.

### Established Capabilities (Prior Literature)
- Compound-scaled CNN classification (EfficientNetB0 [1]).
- Multivariate Gaussian / Mahalanobis normality modeling with pretrained features (PaDiM [3], Mahalanobis [6], Ledoit–Wolf [19]) and PCA dimensionality reduction [7].
- Post-hoc CNN attribution via Grad-CAM [5].
- Hybrid pipelines combining anomaly maps with supervised inspection stages [3], [4].

### Implemented Contributions
- **Domain-separated dual-branch pipeline:** Prevents inappropriate label mixing by training supervised screen-defect classification (MSD) and normality-based anomaly detection (MVTec AD proxy) independently on EfficientNetB0.
- **Branch-specific interpretability:** Pairs Grad-CAM activation maps (screen branch) with spatial squared-Mahalanobis deviation maps (anomaly branch) so outputs retain distinct diagnostic meanings.
- **Transparent evaluation and error analysis:** Explicitly reports minority-class instability (`Good` class support = 3, F1 = 0.286), threshold sensitivity (`T = 369.21` vs. `T = 194.47`), and test-split threshold-tuning optimism.
- **Software engineering prototype:** Provides a modular FastAPI backend (`backend/`), React/TypeScript UI (`frontend/`), Google Colab launcher (`run_in_colab.ipynb`), per-category MVTec reference export script (`new_ml (4).ipynb` STEP 400–403), and unit-tested decision-engine plumbing (`23 passed, 1 skipped`).

### Proposed Contribution (Uncalibrated & Unvalidated)
- **Branch-aware severity normalization and weighted refurbishment decision-support formulation:** Defines calibrated mappings $S_s = g_s(\mathbf{p}_s)$ and $S_h = g_h(a_h)$ onto $[0,1]$, weighted fusion $R = w_s S_s + w_h S_h$, and thresholded recommendations (`Pass`, `Repair`, `Refurbish`, `Replace`) while preserving raw branch evidence and review flags for human technicians.

### Experimentally Supported Distinctions
- On the 1,220-image MSD dataset, fine-tuning `block7a_*` of EfficientNetB0 improved test accuracy from **91.26%** (initial Phase 1 run) and **93.99%** (revised Phase 1 run) to **94.54%**, while highlighting why macro F1 (**0.790**) must accompany accuracy under severe class skew.
- On MVTec AD, comparing a pooled normality model at two executed thresholds demonstrates the sharp precision–recall trade-off between a training-derived 99th-percentile threshold (**T = 369.21**: precision 0.989, recall 0.221, F1 0.361) and a test-selected threshold (**T = 194.47**: precision 0.842, recall 0.462, F1 0.597), exposing the need for category-specific normality references and validation-set calibration.

### Remaining Research Gaps
- Calibration of $g_s$, $g_h$, weights $(w_s, w_h)$, and decision thresholds $(T_1, T_2, T_3)$ against paired device data and repair-cost ground truth.
- Evaluation on genuine internal smartphone hardware images rather than MVTec AD industrial objects.
- Cross-dataset generalization experiments and comparative baselines (ResNet, PaDiM, PatchCore, EfficientAD).

---

## System Architecture

The diagram below distinguishes **implemented components** (solid borders) from **proposed / uncalibrated components** (dashed borders). Note that the FastAPI backend provides a heuristic software prototype for the dashed decision stage so the workflow can be exercised locally, but scientifically that stage remains **uncalibrated and unvalidated end-to-end**.

```mermaid
flowchart TD
    IN["INPUT IMAGES<br/>(Separate, unpaired datasets in current study)"]

    subgraph SC ["SCREEN CLASSIFICATION BRANCH — Implemented & Evaluated"]
        direction TB
        S1["Preprocess RGB (224 x 224)<br/>+ Augmentation (train)"]
        S2["Fine-tuned EfficientNetB0<br/>(block7a_* unfrozen + 4-class head)"]
        S3["Four-Class Softmax Probabilities<br/>(Good, Oil, Scratch, Stain)"]
        S4["Grad-CAM (top_conv, 7 x 7)<br/>Visual Attribution Map"]
        S1 --> S2 --> S3
        S2 --> S4
    end

    subgraph AD ["ANOMALY DETECTION BRANCH — Implemented on MVTec AD Proxy"]
        direction TB
        A1["Preprocess RGB (224 x 224)<br/>(Normal-only reference fitting)"]
        A2["Frozen ImageNet EfficientNetB0<br/>(7 x 7 x 1280 feature tensor)"]
        A3["Feature Standardization<br/>(StandardScaler)"]
        A4["PCA Dimensionality Reduction<br/>(1280 -> 121, ~95.0% variance)"]
        A5["Squared Mahalanobis Scoring<br/>(Ledoit-Wolf shrinkage covariance)"]
        A6["Spatial Anomaly Map (7 x 7)<br/>upsampled heatmap & mask"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6
    end

    IN --> S1
    IN --> A1

    EV["Branch-Specific Evidence Preserved Separately<br/>(y_hat, p_s, Grad-CAM  |  a_h, spatial map, provisional T = 194.47)"]

    S3 --> EV
    S4 --> EV
    A5 --> EV
    A6 --> EV

    subgraph DEC ["DECISION-SUPPORT LAYER — Proposed / Uncalibrated Prototype"]
        direction TB
        D1["Proposed Severity Normalization<br/>S_s = g_s(p_s),  S_h = g_h(a_h) in [0, 1]"]
        D2["Proposed Weighted Fusion<br/>R = w_s * S_s + w_h * S_h"]
        D3["Proposed Refurbishment Support<br/>Pass | Repair | Refurbish | Replace<br/>+ Human-in-the-Loop Review"]
        D1 --> D2 --> D3
    end

    EV -.->|"Requires paired data & calibration"| D1

    classDef impl fill:#e6f0fa,stroke:#2b6cb0,stroke-width:1.5px,color:#1a202c;
    classDef prop fill:#fff5e6,stroke:#c05621,stroke-width:1.5px,stroke-dasharray: 5 5,color:#1a202c;
    classDef io fill:#edf2f7,stroke:#4a5568,stroke-width:1.5px,color:#1a202c;

    class IN,EV io;
    class S1,S2,S3,S4,A1,A2,A3,A4,A5,A6 impl;
    class D1,D2,D3 prop;
```

*Corresponding manuscript reference:* Figure 1 of the submitted paper illustrates the high-level dual-pipeline workflow. No separate raster diagram for Fig. 1 is stored in the local repository; the Mermaid diagram above provides an exact, updated architectural representation distinguishing implemented versus proposed stages.

---

## Technical Methodology

### 1. Screen-Defect Classification Formulation

Given an RGB screen image $I_s \in \mathbb{R}^{224 \times 224 \times 3}$ and label set $\mathcal{C} = \{\text{Good}, \text{Oil}, \text{Scratch}, \text{Stain}\}$ ($K = 4$), the network produces class logits $z_k$ converted to probabilities via Softmax:

$$P(y = k \mid I_s) = \frac{\exp(z_k)}{\sum_{j=1}^{K} \exp(z_j)}, \qquad \hat{y} = \arg\max_{k \in \mathcal{C}} P(y = k \mid I_s)$$

Class-weighted sparse categorical cross-entropy counteracts minority-class scarcity during training. Note that Softmax probabilities express classification confidence, **not** physical damage severity.

### 2. Normality-Based Anomaly Detection Formulation

Given an input image $I_h \in \mathbb{R}^{224 \times 224 \times 3}$, a frozen ImageNet-pretrained EfficientNetB0 extracts a spatial feature tensor:

$$F(I_h) \in \mathbb{R}^{7 \times 7 \times 1280}$$

For each of the 49 spatial feature vectors $\mathbf{f}_i \in \mathbb{R}^{1280}$ (or global average-pooled vector for image-level scoring), reference-training statistics $(\boldsymbol{\mu}_f, \boldsymbol{\sigma}_f)$ standardize the vector element-wise:

$$\tilde{\mathbf{f}}_i = \frac{\mathbf{f}_i - \boldsymbol{\mu}_f}{\boldsymbol{\sigma}_f}$$

PCA projects standardized vectors onto the leading $d = 121$ principal components ($W \in \mathbb{R}^{1280 \times 121}$, retaining **95.01%** variance on the 3,629 MVTec AD training vectors):

$$\mathbf{x}_i = W^{\top}(\tilde{\mathbf{f}}_i - \boldsymbol{\mu}_{\text{PCA}})$$

Using the normal-reference mean $\boldsymbol{\mu}$ and Ledoit–Wolf shrinkage-regularized covariance $\boldsymbol{\Sigma}_{\lambda}$ [19], the squared Mahalanobis anomaly score [6] is:

$$A_i = D_M(\mathbf{x}_i) = (\mathbf{x}_i - \boldsymbol{\mu})^{\top} \boldsymbol{\Sigma}_{\lambda}^{-1} (\mathbf{x}_i - \boldsymbol{\mu})$$

Reshaping $\mathcal{A} = [A_1, \dots, A_{49}]$ into a 7 × 7 grid and upsampling to input resolution produces the spatial anomaly heatmap. Thresholding identifies candidate deviation regions rather than verified physical defects.

### 3. Grad-CAM Visual Attribution

For target class score $y^c$ and convolutional activation maps $A^k_{ij}$ at EfficientNetB0 layer `top_conv` (7 × 7 × 1280) [5]:

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \operatorname{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

where $Z = 7 \times 7 = 49$.

### 4. Proposed Decision-Support Formulation (Uncalibrated)

Given screen probability vector $\mathbf{p}_s$ and hardware anomaly score $a_h$, the paper proposes normalized severities:

$$S_s = g_s(\mathbf{p}_s), \qquad S_h = g_h(a_h), \qquad S_s, S_h \in [0, 1]$$

Combined through non-negative convex weights ($w_s, w_h \ge 0,\; w_s + w_h = 1$):

$$R = w_s S_s + w_h S_h$$

With calibrated thresholds $T_1 < T_2 < T_3$, the intended decision rule is:

$$\text{Decision}(R) = \begin{cases} \text{Pass}, & R < T_1 \\ \text{Repair}, & T_1 \le R < T_2 \\ \text{Refurbish}, & T_2 \le R < T_3 \\ \text{Replace}, & R \ge T_3 \end{cases}$$

### Algorithm 1: Dual-Pipeline Smartphone Inspection

1. Preprocess screen image $I_s$ and anomaly/hardware image $I_h$ independently (224 × 224 RGB).
2. Run fine-tuned EfficientNetB0 on $I_s$ → output $\hat{y}$, $\mathbf{p}_s$, and Grad-CAM heatmap.
3. Run frozen EfficientNetB0 on $I_h$ → standardize → PCA ($1280 \to 121$) → compute Mahalanobis score $a_h$ and spatial anomaly map.
4. Retain both branches' outputs and explanations separately; initialize decision $D \leftarrow \text{deferred}$.
5. *Only if* paired evidence and calibrated mappings, weights, and thresholds exist: compute $S_s, S_h$, fused score $R$, and assign $D$.
6. Return $(\hat{y}, \mathbf{p}_s, \text{Grad-CAM}, a_h, \text{anomaly map}, D)$.

---

## Dataset Descriptions

### Dataset 1: Smartphone Screen Defect Dataset (MSD)

- **Source:** Mobile Phone Defect Segmentation Dataset (Kaggle mirror: `girish17019/mobile-phone-defect-segmentation-dataset`; originally introduced as MSD in Zhang et al., ICASSP 2022 [20]).
- **Total Labeled Images Used:** **1,220** RGB images resized to 224 × 224.
- **Class Distribution (Severe Imbalance):**

| Class | Total Images | Test Support | Share of Total |
|---|---:|---:|---:|
| `Good` | 20 | 3 | 1.6% |
| `Oil` | 400 | 60 | 32.8% |
| `Scratch` | 400 | 60 | 32.8% |
| `Stain` | 400 | 60 | 32.8% |
| **Total** | **1,220** | **183** | **100.0%** |

- **Split Provenance Note:** The submitted paper and the CSV splits loaded during model training (`new_ml (4).ipynb` cell 181: `train.csv`, `validation.csv`, `test.csv`) report **854 / 183 / 183** (train / validation / test). An earlier notebook split script (cell 112, `test_size=0.15` then `0.1765`) printed `853 / 184 / 183`. Both keep the identical test size of 183 (3 `Good`, 60 `Oil`, 60 `Scratch`, 60 `Stain`).
- **Duplicate Audit (`new_ml (4).ipynb` cells 38–48):** Scanning all 2,420 files (images + accompanying segmentation masks) detected **1 exact duplicate** and **289 perceptual-hash duplicate pairs**.

| ![MSD sample images](evidence/classification/mobile_dataset_samples.png) | ![MSD reference defect masks](evidence/classification/mobile_defect_masks.png) |
|:---:|:---:|
| *Genuine notebook output (cell 127): sample images from the MSD screen dataset.* | *Genuine notebook output (cell 26): sample reference defect masks accompanying MSD.* |

### Dataset 2: MVTec AD (Industrial Proxy)

- **Source:** Bergmann et al., CVPR 2019 [2] (Kaggle mirror: `ipythonx/mvtec-ad`).
- **Role:** **Industrial anomaly-detection proxy** — contains 15 industrial object and texture categories (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`). It does **not** contain smartphone motherboards, batteries, or internal electronics.
- **Official Split Used:**

| Split | Normal (`good`) | Anomalous | Total |
|---|---:|---:|---:|
| Training (reference fitting) | 3,629 | 0 | 3,629 |
| Test (evaluation) | 467 | 1,258 | 1,725 |
| **Total** | **4,096** | **1,258** | **5,354** |

- **Per-Category Training Counts (`new_ml (4).ipynb` cell 259):** `hazelnut` (391), `screw` (320), `carpet` (280), `pill` (267), `grid` (264), `wood` (247), `leather` (245), `zipper` (240), `tile` (230), `cable` (224), `metal_nut` (220), `capsule` (219), `transistor` (213), `bottle` (209), `toothbrush` (60).
- **Duplicate Audit (`new_ml (4).ipynb` cells 38, 47):** Scanning 6,612 files (images + ground-truth masks) found **0 exact duplicates** and **563 perceptual-hash duplicate pairs** (common in repetitive industrial textures/aligned object captures).

| ![MVTec AD multi-category samples](evidence/anomaly_detection/mvtec_dataset_samples.png) | ![MVTec AD bottle good sample](evidence/anomaly_detection/mvtec_sample_bottle_good.png) |
|:---:|:---:|
| *Genuine notebook output (cell 27): representative samples and masks from MVTec AD.* | *Genuine notebook output (cell 263): normal reference sample (`bottle/good`).* |

---

## Screen-Classification Pipeline

Implemented in `new_ml (4).ipynb` (cells 180–220) and wrapped for inference in `backend/app/engine/models.py` (`LiveMobileBranch`):

- **Input & Augmentation (`mobile_augmentation`, cell 188):** 224 × 224 × 3 RGB (raw `[0, 255]` float32 passed to EfficientNetB0's internal rescaling); training-time `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.10, 0.10)`, `RandomContrast(0.10)`.
- **Architecture (`MobileDefectEfficientNetB0`, cell 191):**
  - `EfficientNetB0` (ImageNet weights, `include_top=False`)
  - `GlobalAveragePooling2D` → `Dropout(0.30)` → `Dense(128, ReLU)` → `Dropout(0.30)` → `Dense(4, Softmax)`
- **Two-Phase Training:**
  - **Phase 1 (Frozen Backbone, cell 196):** `Adam(lr=1e-3)`, sparse categorical cross-entropy, up to 8 epochs, class weights `{good: 5.0, oil: 1.0, scratch: 1.0, stain: 1.0}`. (An earlier baseline run in cell 142 used balanced sklearn weights `{good: 15.23, oil: 0.76, scratch: 0.76, stain: 0.76}`.)
  - **Phase 2 (Partial Fine-Tuning, cells 206–210):** Unfroze `block7a_*` through top layers; recompiled with `Adam(lr=1e-5)`, `EarlyStopping` + `ReduceLROnPlateau` + `ModelCheckpoint` monitoring `val_accuracy`. Best checkpoint reached at Epoch 1 (**val_accuracy = 0.9617**, **val_loss = 0.1219**; early stopped at Epoch 4, weights restored from Epoch 1; checkpoint size 26.78 MB).
- **Saved Artifact (external):** `FINAL_mobile_defect_classifier.keras`

![Augmented mobile screen training samples](evidence/classification/mobile_augmented_samples.png)
*Genuine notebook output (cell 134): example augmented screen-defect training images.*

---

## Industrial Anomaly-Detection Pipeline

Implemented in `new_ml (4).ipynb` (cells 258–297) and wrapped in `backend/app/engine/models.py` (`LiveHardwareBranch`):

1. **Frozen Feature Extraction:** ImageNet-pretrained `EfficientNetB0(include_top=False)` maps each 224 × 224 × 3 image to a 7 × 7 × 1280 feature map. Global average pooling yields a 1280-D vector per image; flattening spatial positions yields 49 vectors of 1280-D per image (177,821 spatial vectors across the 3,629 training images).
2. **Standardization:** `StandardScaler` fit on the 3,629 training global vectors (`mean ≈ 0`, `std ≈ 1.0`, zero NaN/Inf) and reused for test images and spatial vectors.
3. **PCA Dimensionality Reduction:** `PCA` reduces 1280 → **121 components**, explaining **95.006%** of training variance (top-10 ratios: 0.131, 0.089, 0.077, 0.070, 0.064, 0.063, 0.059, 0.057, 0.045, 0.042).
4. **Covariance & Distance Modeling:** `LedoitWolf` shrinkage covariance [19] is fit **pooled across all 15 MVTec categories** in 121-D PCA space (training distances: min 12.61, median 99.94, mean 115.94, max 721.89, std 83.15). A separate spatial reference (`spatial_ref`) is fit across the 177,821 projected training spatial vectors.
5. **Thresholding:**
   - Training-derived 99th-percentile threshold: **369.21** (cell 273; yields 1.02% flagged training images).
   - **Provisional threshold reported in paper:** **194.47** (60th percentile of **test** anomaly scores, F1-optimized on the test split, cells 284–286). Because this threshold used the test set, the resulting F1 is optimistic and must be re-selected on an independent validation split.
6. **Per-Category Upgrade Path (Code Only, Not in Paper Results):** `new_ml (4).ipynb` STEP 402–403 adds per-category normality references and exports plain NumPy arrays (`mvtec_bundle.npz`) to address the multi-category pooling blur. Note: in `backend/app/engine/artifacts.py`, the app also fixes a double-centering bug found in the final notebook test cells (`predict_mvtec` / `localize_mvtec_anomaly`) where the mean was subtracted twice before calling `LedoitWolf.mahalanobis`.

---

## Explainable AI and Grad-CAM

### Why Grad-CAM Is Used
Refurbishment engineers require evidence showing *which* screen regions drove a classification prediction before authorizing repairs. Grad-CAM [5] provides fast, architecture-compatible visual attribution without altering the trained classifier.

### How Heatmaps Are Generated in This Project
1. Build a sub-model from `efficientnetb0` exposing both `top_conv` (7 × 7 × 1280) and backbone output (`new_ml (4).ipynb` cell 224; `backend/app/engine/models.py` lines 51–80).
2. Forward-pass the 224 × 224 image under `tf.GradientTape()` and record the predicted class score $y^c$.
3. Global-average-pool gradients $\partial y^c / \partial A_{ij}^k$ across the 7 × 7 grid to obtain channel weights $\alpha_k^c$.
4. Compute $\operatorname{ReLU}(\sum_k \alpha_k^c A^k)$, normalize to $[0, 1]$, and bilinearly upsample to input resolution with a jet colormap overlay ($\alpha = 0.45$).
5. Threshold at `0.50` to produce an approximate binary mask and bounding box (`cell 234`, `cell 238–239`) for rough affected-area estimation.

### Actual Grad-CAM and Spatial Map Visualizations

| ![Grad-CAM scratch overlay](evidence/explainability/gradcam_scratch_sample.png) | ![Grad-CAM bounding box](evidence/explainability/gradcam_bbox_localization.png) | ![Grad-CAM binary mask](evidence/explainability/gradcam_defect_mask.png) |
|:---:|:---:|:---:|
| *Genuine notebook output (cell 230; paper Fig. 3): Grad-CAM overlay for `scratch` (100.00% Softmax confidence).* | *Genuine notebook output (cell 238): approximate bounding box derived from thresholded Grad-CAM.* | *Genuine notebook output (cell 239): binary activation mask (`GRADCAM_THRESHOLD = 0.50`).* |

| ![MVTec spatial anomaly heatmap](evidence/anomaly_detection/mvtec_localization_heatmap.png) | ![MVTec post-processed localization](evidence/anomaly_detection/mvtec_localization_postprocessed.png) |
|:---:|:---:|
| *Genuine notebook output (cell 295; paper Fig. 5): spatial Mahalanobis anomaly heatmap on MVTec AD `bottle/broken_large/000.png`.* | *Genuine notebook output (cell 347): post-processed anomaly localization overlay (note: `broken_large/000.png` global score 157.32 < 194.47 in cell 355).* |

### Examining Correct vs. Incorrect Predictions & Supporting Human Inspection
- **Correct predictions (e.g., `scratch` above):** Engineers check whether high-activation blobs overlap visible linear scratches rather than bezels, glare, or home-button geometry. Notice in Fig. 3 above that activation concentrates near the upper-middle screen area and spans several faint scratches—yet also bleeds slightly toward border reflections, confirming why visual review is essential.
- **Incorrect / low-confidence predictions:** In `backend/app/engine/fusion.py`, the inspection UI flags predictions for human review when Softmax confidence `< 0.60`, when the predicted class is `good` (weakest class, F1 = 0.286), or when the anomaly score lies within ±10% of the threshold.
- **Complementarity:** Grad-CAM answers *"which regions contributed to class $c$?"*, whereas the spatial Mahalanobis map answers *"which 7 × 7 patches deviate from the normal-reference distribution?"*

### Explicit Limitations of Grad-CAM
- **Not causal proof:** High gradient-weighted activation shows correlation with the logit, not causal necessity or defect semantics.
- **Coarse resolution:** `top_conv` is 7 × 7 on a 224 × 224 input (each cell spans 32 × 32 pixels), so upsampled heatmaps cannot trace fine hairline cracks or provide precise pixel-level defect boundaries.
- **Unreliable on minority/misclassified samples:** For the `Good` class (no defect), Grad-CAM highlights background context rather than damage; the backend explicitly suppresses the defect mask when `predicted_class == "good"`.
- **Single-sample visual evidence:** Only a `scratch` Grad-CAM example is archived from the executed notebook; systematic evaluation across all 4 classes (including misclassified examples) remains a **planned evaluation**.

---

## Proposed Refurbishment Decision Support

> **Status: Proposed Formulation / Heuristic Software Prototype (Uncalibrated & Unvalidated End-to-End).**
> The submitted paper does **not** report validated refurbishment decision accuracy.

The paper proposes converting branch outputs to $[0, 1]$ severities and computing a weighted score $R = w_s S_s + w_h S_h$ mapped to `Pass`, `Repair`, `Refurbish`, or `Replace` (Eqs. 11–13, 20).

In the local web application (`backend/app/engine/severity.py`, `fusion.py`, `cost.py`), a **manually configured heuristic prototype** is implemented for interactive demonstration and testing:
- **Screen severity (heuristic default):** `type_factor` (`oil=0.55`, `stain=0.80`, `scratch=1.00`) × `(0.80 × area/60% + 0.20 × confidence)`.
- **Hardware severity (heuristic default):** `0.40 × area/30% + 0.35 × intensity + 0.25 × (score/threshold)/3` (capped below `none` band when score `< threshold`).
- **Default fusion weights & bands:** `0.60` mobile / `0.40` hardware; `< 0.10` Pass, `< 0.35` Repair, `< 0.65` Refurbish, `≥ 0.65` Replace.
- **Safety/cost overrides:** Detected defects cannot `Pass`; `Critical` branch escalates to `Replace`; estimated repair cost ≥ 60% of device value escalates to `Replace`.
- **Bug fixes applied relative to earlier notebook cells:** Resolved an unreachable `elif area >= 50` scratch branch, fixed a label-mismatch bug where `Low` and `Critical` mapped to `0.0` before fusion, removed min-max heatmap normalization that forced normal images to look anomalous, and fixed double mean-centering in `LedoitWolf` scoring.

**Scientific Disclaimer:** All weights, factors, cost estimates, and thresholds in `backend/app/config.py` are **uncalibrated engineering defaults**, not validated research findings. Calibrating them requires paired smartphone screen + internal-hardware images, technician severity grading, and repair-cost ground truth.

---

## Experimental Setup

| Aspect | Screen Classification Branch | Industrial Anomaly-Detection Branch |
|---|---|---|
| Dataset | MSD (1,220 labeled RGB images) | MVTec AD (3,629 train / 1,725 test) |
| Split | 854 train / 183 val / 183 test (random seed 42) | Official MVTec train (normal-only) / test |
| Image resolution | 224 × 224 × 3 RGB | 224 × 224 × 3 RGB |
| Backbone | EfficientNetB0 (ImageNet, `block7a_*` fine-tuned) | EfficientNetB0 (ImageNet, completely frozen) |
| Training framework | TensorFlow `2.20.0` (Google Colab, notebook cell 117) | TensorFlow + scikit-learn (`StandardScaler`, `PCA`, `LedoitWolf`) |
| Optimization | Phase 1: `Adam(1e-3)`; Phase 2: `Adam(1e-5)`, class weights `{0: 5.0, 1: 1.0, 2: 1.0, 3: 1.0}` | Closed-form standardization, PCA (`n=121`), Ledoit–Wolf shrinkage |
| Key metrics | Accuracy, Precision, Recall, Macro F1, Weighted F1, Confusion Matrix | Precision, Recall, F1, Balanced Accuracy, ROC-AUC, PR-AUC, Confusion Matrix |

**Metric Definitions:** Standard binary / class-wise definitions apply: Accuracy = $(TP+TN)/(TP+TN+FP+FN)$, Precision = $TP/(TP+FP)$, Recall = $TP/(TP+FN)$, $F_1 = 2 \cdot \text{Precision}\cdot\text{Recall}/(\text{Precision}+\text{Recall})$, and Balanced Accuracy = $\tfrac{1}{2}(\text{TPR} + \text{TNR})$.

---

## Experimental Validation and Explainable AI

### Proposed Cross-Dataset Validation Design (Faculty Requirement)

> **Status: Planned Experiment — NOT Yet Executed.** Cross-validation results are **not** reported because no executed CV runs exist in the submitted paper or local notebook.

The faculty mentor proposed evaluating generalization using **two datasets for training, one independent dataset for testing, and three-fold cross-validation**. Executing this rigorously requires addressing six scientific prerequisites:

1. **Dataset Compatibility Assessment:** MSD and MVTec AD are **incompatible** for joint training or cross-dataset CV—MSD contains 4-class smartphone screen-surface defects (`Good`, `Oil`, `Scratch`, `Stain`), whereas MVTec AD contains 15 unrelated industrial objects/textures (`bottle`, `screw`, `carpet`, etc.) with binary normal/anomaly labels. Mixing them would conflate visual domains and label semantics.
2. **Valid Alternative Dataset Trio (for Screen-Defect Cross-Dataset Validation):**
   - **Dataset A:** MSD [20] (1,220 images: `Good`, `Oil`, `Scratch`, `Stain`).
   - **Dataset B:** SSGD [21] (2,504 high-resolution smartphone screen glass images, 7 defect types — requires verified semantic label mapping).
   - **Dataset C:** An independent real-world smartphone inspection dataset collected across varied camera viewpoints, manufacturers, and ambient lighting (e.g., secondary-market grading images), **strictly held out** from all training/tuning steps.
3. **Label Mapping Protocol:** Unify only semantically identical defects (e.g., mapping scratch/contamination subclasses) or restrict cross-dataset testing to a shared binary `defect` vs. `normal` screen task when defect taxonomies do not align one-to-one.
4. **Domain Shift Control:** Evaluate zero-shot transfer (e.g., train MSD + SSGD → test held-out real-world dataset) alongside illumination/resolution normalization and report per-domain macro F1, balanced accuracy, and calibration error (ECE).
5. **Data Leakage & Duplicate Prevention:** Because perceptual-hash auditing (`new_ml (4).ipynb` cells 38–48) already detected near-duplicate pairs within MSD (289 pairs across 2,420 files including masks) and MVTec AD (563 pairs across 6,612 files), group/cluster near-duplicate images **before** fold assignment so identical or burst-captured frames never span train and test folds.
6. **Three-Fold Stratified Cross-Validation & Class Support:** Standard 3-fold CV on MSD's 20 `Good` images leaves only ~6–7 `Good` images per validation fold—still statistically noisy (high variance). Collecting additional verified `Good` images (target ≥ 200+) is strongly recommended before reporting cross-validated minority-class metrics.

### Explainable AI Validation Role
Within each CV fold, Grad-CAM [5] should be audited qualitatively (true positives, false positives, false negatives) and quantitatively via pointing-game or IoU overlap against MSD's existing pixel-level ground-truth masks to verify that explanations stay anchored on real defects across domain shifts.

---

## Results and Comparison with Existing Research

### 1. Screen-Classification Results (Submitted Paper Table II & Notebook Cells 214–217)

Fine-tuned `MobileDefectEfficientNetB0` evaluated on the held-out MSD test split ($n = 183$, test loss = `0.1672`):

| Class | Precision | Recall | F1-score | Test Support |
|---|---:|---:|---:|---:|
| `Good` | 0.250 | 0.333 | **0.286** | **3** |
| `Oil` | 0.966 | 0.950 | 0.958 | 60 |
| `Scratch` | 0.967 | 0.967 | 0.967 | 60 |
| `Stain` | 0.950 | 0.950 | 0.950 | 60 |
| **Overall Accuracy** | — | — | **94.5% (0.9454)** | **183** |
| **Macro F1** | 0.783 | 0.800 | **0.790 (0.7901)** | 183 |
| **Weighted F1** | 0.949 | 0.945 | **0.947 (0.9472)** | 183 |

![Fine-tuned Mobile Screen Confusion Matrix](evidence/classification/confusion_matrix_finetuned_paper.png)
*Re-rendered from exact reported counts in paper Fig. 2 / Table II and verified in `new_ml (4).ipynb` cell 217 (`[[1,1,0,1], [2,57,0,1], [1,0,58,1], [0,1,2,57]]`; 173 / 183 = 94.54%). Note: `paper_figures/confusion_matrix.png` in the workspace is from an earlier 91.26% Phase 1 run and is archived separately under `evidence/classification/confusion_matrix_phase1_nb.png`.*

### 2. MVTec AD Anomaly-Detection Results (Submitted Paper Table III & Notebook Cell 286)

Pooled PCA–Mahalanobis model evaluated on MVTec AD test split ($n = 1,725$: 467 normal, 1,258 anomalous) at provisional threshold **T = 194.47**:

| Metric | Value | Notes |
|---|---:|---|
| Precision | **0.842** (0.8420) | 581 / (581 + 109) |
| Recall | **0.462** (0.4618) | 581 / (581 + 677) — **677 missed anomalies** |
| F1-score | **0.597** (0.5965) | At test-selected threshold (optimistic) |
| Balanced Accuracy | **0.614** (0.6142) | 0.5 × (TPR + TNR) = 0.5 × (0.4618 + 0.7666) |
| ROC-AUC | **0.681** (0.6807) | Threshold-independent ranking |
| PR-AUC | **0.867** (0.8666) | Elevated in part by 72.9% anomaly prevalence (1,258 / 1,725) |
| Accuracy | 0.544 (0.5443) | (358 + 581) / 1,725 (not emphasized in paper Table III) |
| Threshold | **194.47** (194.4695) | 60th percentile of **test** scores (provisional) |

Confusion matrix counts (paper Fig. 4 & notebook cell 286): **True Normal (TN) = 358**, **False Anomaly (FP) = 109**, **Missed Anomalies (FN) = 677**, **Detected Anomalies (TP) = 581**.

![MVTec AD Confusion Matrix](evidence/anomaly_detection/mvtec_confusion_matrix_paper.png)
*Re-rendered from exact reported counts in paper Fig. 4 / Table III and verified in `new_ml (4).ipynb` cell 286.*

### 3. Technical Interpretation of Current Results

1. **High overall accuracy vs. minority-class instability:** The **94.5%** accuracy and **0.947** weighted F1 are heavily dominated by the three 60-sample defect classes (`Oil`, `Scratch`, `Stain`, all F1 ≥ 0.950). With only **3 `Good` test images**, a single misclassification drops `Good` recall by 33.3 percentage points (here: 1 TP, 1 predicted `Oil`, 1 predicted `Stain`; F1 = **0.286**). Macro F1 (**0.790**) therefore gives the more informative summary of balanced performance.
2. **High precision vs. low recall in anomaly detection:** At `T = 194.47`, **84.2%** of flagged images are truly anomalous (useful for reducing false alarms), yet **53.8% of actual anomalies (677 / 1,258) are missed**. In refurbishment screening, high false-negative rates pose a direct quality-control risk.
3. **Why pooled ROC-AUC is limited (0.681):** Fitting **one** Gaussian normality reference across all 15 structurally diverse MVTec categories (e.g., screws, carpets, bottles, pills) blurs the definition of "normal," causing inter-category variance to dominate intra-category defect deviation.
4. **PR-AUC context:** The **0.867 PR-AUC** must be interpreted alongside the dataset's **72.9%** positive (anomaly) prevalence; even a random classifier achieves a baseline PR-AUC of 0.729 on this test split.
5. **Threshold-selection optimism:** `T = 194.47` was chosen by maximizing F1 across percentiles of the **test** scores (60th percentile). Independent validation-set calibration is mandatory before deployment.

### 4. Published Research Comparisons (Non-Equivalent Protocols — Context Only)

> **Important Scientific Caveat:** Published MVTec AD benchmarks typically fit **one model per category** (15 separate models) and evaluate image-level AUROC averaged across categories. Our submitted result fits **one pooled normality reference** across all 15 categories simultaneously using frozen EfficientNetB0 + PCA(121) + Ledoit–Wolf Mahalanobis. **These numbers are NOT directly comparable as head-to-head rankings**; they contextualize the gap caused by pooling and model simplicity.

| Research paper | Model | Dataset | Evaluation protocol | Metric | Published result | Independently reproduced here? |
|---|---|---|---|---|---:|---|
| Defard et al., ICPR 2021 [3] | PaDiM | MVTec AD | Per-category unsupervised (15 models) | Image-level ROC-AUC | ~95.3% | **No** (Planned) |
| Li et al., CVPR 2021 [12] | CutPaste | MVTec AD | Per-category self-supervised (15 models) | Image-level ROC-AUC | 95.2% | **No** |
| Zavrtanik et al., ICCV 2021 [13] | DRAEM | MVTec AD | Per-category reconstruction + discriminative | Image-level ROC-AUC | 98.0% | **No** |
| Gudovskiy et al., WACV 2022 [14] | CFLOW-AD | MVTec AD | Per-category normalizing flows | Image-level ROC-AUC | 98.26% | **No** |
| Roth et al., CVPR 2022 [4] | PatchCore | MVTec AD | Per-category memory bank (15 models) | Image-level ROC-AUC | 99.1% | **No** (Planned) |
| Liu et al., CVPR 2023 [23] | SimpleNet | MVTec AD | Per-category feature adapter + discriminator | Image-level ROC-AUC | 99.6% | **No** |
| Batzner et al., WACV 2024 [24] | EfficientAD | MVTec AD | Per-category PDN student–teacher + AE | Image-level ROC-AUC | 99.1% | **No** |
| **This study (Submitted paper)** | **Frozen EfficientNetB0 + PCA(121) + Mahalanobis** | **MVTec AD (proxy)** | **Single pooled reference across all 15 categories** | **Image-level ROC-AUC** | **68.1% (0.681)** | **Yes (reported result)** |

*Screen-defect literature note:* Directly comparable 4-class classification accuracies on the exact same MSD 854/183/183 split (including the 20 `Good` images) could not be verified from published papers, because FDSNeT [20] evaluates pixel-level **semantic segmentation** (mIoU) on the 3 defect classes (`Oil`, `Scratch`, `Stain`) and SSGD [21] evaluates a different 7-class dataset. We therefore refrain from inventing an apples-to-apples classification leaderboard.

---

## Experimental Comparison and Ablation Studies

### Executed Internal Comparisons (Verified in `new_ml (4).ipynb`)

#### A. Screen-Classification Training Progression (Same Test Split, $n = 183$)

| Stage | Notebook Cells | Backbone Status | Class Weights (`G / O / Sc / St`) | Test Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---:|---:|---:|
| Initial Phase 1 baseline | Cells 142, 155–156 | Frozen | `15.23 / 0.76 / 0.76 / 0.76` | 91.26% | 0.8115 | 0.9205 |
| Revised Phase 1 run | Cells 196, 198, 200 | Frozen | `5.0 / 1.0 / 1.0 / 1.0` | 93.99% | 0.7959 | 0.9400 |
| **Fine-tuned (paper Table II)** | **Cells 206–217** | **`block7a_*` unfrozen (`lr=1e-5`)** | **`5.0 / 1.0 / 1.0 / 1.0`** | **94.54%** | **0.7901** | **0.9472** |

*Observation:* Higher test accuracy under lower `Good` weight (`5.0` vs. `15.23`) coincided with **lower macro F1** (`0.7901` vs. `0.8115`)—because the initial run caught all 3 `Good` test samples (`recall = 1.000`, `precision = 0.300`) at the expense of `Stain` recall (`0.833`). This further illustrates the instability of `n = 3` minority-class evaluation.

#### B. MVTec AD Threshold Selection Comparison (Executed, Same Pooled Scores, $n = 1,725$)

| Threshold Strategy | Notebook Cell | Threshold | TN / FP / FN / TP | Precision | Recall | F1 | Balanced Acc. | Accuracy |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 99th-pct training normal distances | Cells 273, 279, 281 | 369.21 | 464 / 3 / 980 / 278 | 0.989 | 0.221 | 0.361 | 0.607 | 0.430 |
| 60th-pct **test** scores (F1-opt., paper) | Cells 284–286 | 194.47 | 358 / 109 / 677 / 581 | 0.842 | 0.462 | 0.597 | 0.614 | 0.544 |

![MVTec AD Threshold Trade-Off](evidence/anomaly_detection/mvtec_threshold_ablation.png)
*Plotted from executed outputs in `new_ml (4).ipynb` cells 281 and 286.*

### Planned Baselines and Ablations (Not Yet Executed)

| Study Category | Experiment | Status | Purpose / Metrics |
|---|---|---|---|
| Classification baseline | ResNet50 / ResNet18 [10] & VGG16 [11] on identical MSD split | `Planned Experiment` | Compare accuracy, macro/weighted F1, per-class F1, latency, parameters |
| Anomaly baseline | Per-category PCA–Mahalanobis (script ready in STEP 402) | `Future Evaluation` | Quantify ROC-AUC / PR-AUC gain from removing multi-category pooling |
| Anomaly baseline | Mahalanobis **without** PCA (direct 1280-D Ledoit–Wolf) | `Planned Experiment` | Measure PCA dimensionality-reduction contribution vs. shrinkage alone |
| Anomaly baseline | PaDiM [3], PatchCore [4], EfficientAD [24], Dinomaly [25] | `Planned Experiment` | Fair per-category comparison on ROC-AUC, PR-AUC, F1, Pixel-AUROC / PRO |
| Component ablation | Remove `StandardScaler` prior to PCA | `Planned Experiment` | Assess variance-scaling sensitivity across high-activation channels |
| Component ablation | PCA variance retention sweep (80%, 90%, 95%, 99%) | `Planned Experiment` | Evaluate accuracy–dimension–runtime trade-off |
| Threshold ablation | Validation-split threshold selection (Youden's J / target TPR ≥ 90%) | `Planned Experiment` | Eliminate test-set threshold-selection bias |
| Localization / XAI | Grad-CAM vs. Grad-CAM++ & mask IoU against MSD ground-truth masks | `Planned Experiment` | Quantify attribution faithfulness and spatial overlap |
| Decision-layer ablation | Calibrated fusion vs. single-branch rules on paired real-device data | `Future Evaluation` | Validate `Pass`/`Repair`/`Refurbish`/`Replace` empirically |

---

## Implementation Evidence

All visual evidence below is organized under [`evidence/`](evidence/) with provenance documented in [`evidence/architecture/README.md`](evidence/architecture/README.md) and machine-readable metrics in [`evidence/evaluation/metrics_summary.json`](evidence/evaluation/metrics_summary.json).

### Training Curves (Genuine Notebook Output — Paper Fig. 6)

![Phase 1 Training and Validation Curves](evidence/training/phase1_training_curves.png)
*Genuine notebook output (`paper_figures/training_curves.png`, cells 146–147): Phase 1 training and validation accuracy and loss over 8 epochs (note: represents Phase 1 convergence behavior prior to fine-tuning; final test evaluation is Table II).*

### Earlier Phase 1 Confusion Matrix (Distinguished from Fine-Tuned Paper Result)

![Phase 1 Notebook Confusion Matrix](evidence/classification/confusion_matrix_phase1_nb.png)
*Genuine notebook output (`paper_figures/confusion_matrix.png`, cell 157): **earlier Phase 1 run** achieving 167 / 183 = **91.26%** (`[[3,0,0,0],[1,55,1,3],[1,0,59,0],[5,3,2,50]]`). Preserved explicitly for provenance so it is not confused with the fine-tuned **94.54%** model reported in paper Fig. 2 / Table II.*

### Verified Paper Figure Traceability

| Paper Item | Content | Local Evidence Asset | Provenance Type |
|---|---|---|---|
| Fig. 1 | Dual-pipeline workflow | Mermaid diagram above | Recreated from paper & code |
| Fig. 2 / Table II | Screen confusion matrix (94.54%) | `evidence/classification/confusion_matrix_finetuned_paper.png` | Re-rendered from exact counts |
| Fig. 3 | Grad-CAM `scratch` visualization | `evidence/explainability/gradcam_scratch_sample.png` | Genuine notebook output |
| Fig. 4 / Table III | MVTec confusion matrix (`T=194.47`) | `evidence/anomaly_detection/mvtec_confusion_matrix_paper.png` | Re-rendered from exact counts |
| Fig. 5 | MVTec anomaly-localization heatmap | `evidence/anomaly_detection/mvtec_localization_heatmap.png` | Genuine notebook output |
| Fig. 6 | Training & validation curves | `evidence/training/phase1_training_curves.png` | Genuine notebook output |

### Verified Software Test Output (Local Execution)

Executed in this workspace using `backend/.venv/bin/python -m pytest -q`:

```text
.......................                                                  [100%]
23 passed, 1 skipped in 12.21s
```

- **23 passed:** Decision-engine logic, severity normalization, override rules, fusion math, and FastAPI REST API endpoints (`test_decision.py`, `test_api.py`).
- **1 skipped:** `test_live_engine.py` (requires TensorFlow and externally stored `.keras` / `.npz` / `.pkl` model artifacts).

---

## Installation

### Python Compatibility
- **Demo mode (API + React UI + decision-layer tests):** Python 3.10+ (verified locally on Python `3.14.3` via `backend/.venv`).
- **Live ML inference (TensorFlow):** Requires **Python 3.10–3.12** (`backend/requirements-ml.txt` specifies `tensorflow>=2.16,<2.21`; TensorFlow wheels are not supported on Python 3.14).

### Local Setup — Demo Mode & Unit Tests (macOS / Linux)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Local Setup — Live Inference (Optional, Requires Python 3.10–3.12 & External Models)

```bash
cd backend
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements-dev.txt -r requirements-ml.txt
```

### Core Dependencies
- **Notebook training (`new_ml (4).ipynb`):** `tensorflow==2.20.0` (Colab), `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `opencv-python`, `pillow`, `imagehash`, `kagglehub`, `tqdm`, `albumentations`.
- **Backend (`backend/requirements.txt`):** `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `python-multipart>=0.0.9`, `numpy>=1.26`, `opencv-python-headless>=4.10`, `pillow>=10.4`, `pydantic>=2.7`, `pymongo>=4.8`, `anthropic>=0.60`.

---

## Execution and Reproducibility

### Verified Local Commands

1. **Run unit tests (verified locally: `23 passed, 1 skipped`):**
   ```bash
   cd backend
   .venv/bin/python -m pytest -q
   ```

2. **Start the local web application (demo mode when `models/` lacks trained weights):**
   ```bash
   cd backend
   .venv/bin/uvicorn app.main:app --port 8010
   ```
   Open `http://localhost:8010` (Swagger API docs at `http://localhost:8010/docs`). Results in demo mode are explicitly flagged as **simulated**.

3. **Run live inference against externally stored trained models (Google Colab — recommended for reproducing original Drive environment):**
   - Upload `refurb_ai_app.zip` to `MyDrive/` and place trained models under `MyDrive/smartphone_refurbishment_ai/models/`.
   - Open [`run_in_colab.ipynb`](run_in_colab.ipynb) and run cells sequentially.

4. **Point local server to downloaded model artifacts (requires Python 3.10–3.12 + `requirements-ml.txt`):**
   ```bash
   export ARTIFACTS_DIR="/path/to/smartphone_refurbishment_ai/models"
   cd backend
   .venv312/bin/uvicorn app.main:app --port 8010
   ```

### Dataset Preparation & Notebook Training Reproduction
- Training, PCA fitting, Mahalanobis scoring, Grad-CAM generation, and MVTec localization live inside [`new_ml (4).ipynb`](new_ml%20%284%29.ipynb) (executed in Google Colab with KaggleHub downloads for `girish17019/mobile-phone-defect-segmentation-dataset` and `ipythonx/mvtec-ad`).
- **Missing standalone CLI scripts:** There are currently **no** standalone `train.py`, `evaluate.py`, `gradcam.py`, or `anomaly_score.py` CLI scripts outside the Jupyter notebook and FastAPI service, and `models/` currently contains only [`models/README.md`](models/README.md). Extracting reproducible CLI entry points and freezing random seeds/requirements versions is part of our reproducibility roadmap.

### Key Output Locations
- Inspection JSON records & uploaded media (when running the app): `data/inspections/` and `data/media/` (or `DATA_DIR`).
- Notebook outputs (Colab Drive path): `smartphone_refurbishment_ai/models/` and `smartphone_refurbishment_ai/results/`.
- Verified research figures & metrics summary (this repo): `evidence/`.

---

## Repository Structure

```text
anomaly detector/
├── README.md                                  # This research documentation
├── Unified_Anomaly_Detection_Project_Summary.pdf
├── new_ml (4).ipynb                           # Main training, XAI, MVTec & STEP 400-403 export notebook
├── new_ml (4).backup.ipynb                    # Backup snapshot of training notebook
├── run_in_colab.ipynb                         # Google Colab launcher for the web console
├── export_research_figures.py                 # Helper script for extracting notebook figures
├── refurb_ai_app.zip                          # Packaged app archive for Colab deployment
├── backend/
│   ├── app/
│   │   ├── config.py                          # Env configuration & heuristic default settings
│   │   ├── main.py                            # FastAPI REST endpoints
│   │   ├── model_card.py                      # Recorded model metrics & limitations
│   │   ├── store.py                           # JSON / MongoDB persistence
│   │   └── engine/                            # Inference, XAI, severity, fusion, cost, report modules
│   ├── tests/                                 # test_api.py, test_decision.py, test_live_engine.py
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── requirements-ml.txt
├── frontend/                                  # React + TypeScript inspection console (Vite)
├── models/
│   └── README.md                              # Instructions for placing external .keras / .npz / .pkl files
├── paper_figures/                             # Extracted notebook figures (Phase 1 CM, curves, Grad-CAM)
├── research_figures_selected/                 # Selected raw notebook figure exports
└── evidence/                                  # Curated, provenance-tagged research evidence
    ├── architecture/README.md                 # Complete asset provenance table
    ├── classification/                        # Fine-tuned CM (re-rendered), Phase 1 CM, MSD samples/masks
    ├── anomaly_detection/                     # MVTec CM, threshold ablation, localization heatmaps
    ├── explainability/                        # Grad-CAM overlay, bounding box, binary mask
    ├── training/                              # Phase 1 accuracy & loss curves
    └── evaluation/metrics_summary.json        # Machine-readable verified metrics record
```

---

## Limitations

1. **Severe class imbalance in screen data:** Only 20 `Good` images exist in MSD (14 train, 3 validation, 3 test). Test F1 for `Good` (**0.286**) is statistically unstable.
2. **Proxy anomaly dataset:** MVTec AD evaluates industrial objects and textures, **not** internal smartphone hardware (PCBs, batteries, connectors, flex cables). It cannot establish real-device hardware-fault generalization.
3. **Low anomaly recall and missed defects:** At `T = 194.47`, **677 of 1,258** anomalous test samples (**53.8%**) are missed.
4. **Pooled normality reference:** Fitting one Gaussian reference across all 15 MVTec categories lowers discrimination (ROC-AUC **0.681**) compared to category-specific modeling.
5. **Optimistic threshold selection:** `T = 194.47` was chosen at the 60th percentile of **test** scores (F1 optimization), introducing selection bias.
6. **Uncalibrated, unvalidated decision layer:** Branch fusion weights, severity functions, and `Pass`/`Repair`/`Refurbish`/`Replace` thresholds have not been validated on paired smartphone datasets or technician ground truth.
7. **Qualitative, coarse explainability:** Grad-CAM operates on a 7 × 7 grid and is neither causal proof nor exact pixel-level segmentation. Only a single `scratch` example is archived from the notebook.
8. **Missing external baselines & CV:** ResNet, PaDiM, PatchCore, and cross-dataset 3-fold CV evaluations have not yet been executed.
9. **Near-duplicate sensitivity:** Perceptual-hash scanning detected near-duplicate pairs within both MSD and MVTec directories (including mask files); future CV splits must group duplicates to prevent leakage.
10. **Small split-count discrepancy in notebook history:** An earlier split cell printed `853/184/183`, whereas the loaded CSV split used for reported training is `854/183/183`.

---

## Future Work

1. **Balanced Real-Device Data Collection:** Acquire ≥ 200+ verified `Good` screen images plus genuine internal smartphone hardware images across manufacturers, models, lighting, and wear levels.
2. **Per-Category & Multi-Model Anomaly Evaluation:** Evaluate the STEP 402 per-category normality references and benchmark against Mahalanobis-without-PCA, PaDiM [3], PatchCore [4], SimpleNet [23], EfficientAD [24], and Dinomaly [25] (including Pixel-AUROC / PRO localization metrics).
3. **Cross-Dataset & Leak-Free Validation:** Execute duplicate-grouped 3-fold CV and cross-dataset testing across MSD [20], SSGD [21], and an independent held-out real-world dataset.
4. **Validation-Split Calibration & Decision Ground Truth:** Replace test-set threshold tuning with validation-set calibration (or cost-sensitive operating points targeting high recall), and fit $(g_s, g_h, w_s, w_h, T_1, T_2, T_3)$ against technician refurbishment labels and actual repair costs.
5. **Systematic XAI Auditing:** Generate Grad-CAM/Grad-CAM++ examples for correct and misclassified samples across all four classes and quantify overlap with MSD ground-truth masks.
6. **Standalone Reproducible CLI & Edge Optimization:** Refactor notebook training/evaluation into scriptable CLI modules (`train.py`, `eval.py`, `gradcam.py`), pin exact package versions, and benchmark quantization / ONNX / TensorFlow Lite inference latency.
7. **Multimodal Diagnostics:** Extend vision inspection with battery, touch, audio, camera, and thermal telemetry under human-in-the-loop review.

---

## Research References

Verified bibliography of **25 references** building on the 18 references in the submitted manuscript and adding 7 verified foundational/recent works (2022–2025). Publication status (`[Published]` vs. `[Preprint]`) is explicitly labeled.

1. **[Published]** M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 97, 2019, pp. 6105–6114. Official link: https://proceedings.mlr.press/v97/tan19a.html
2. **[Published]** P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD—A comprehensive real-world dataset for unsupervised anomaly detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 9592–9600. DOI: https://doi.org/10.1109/CVPR.2019.00982
3. **[Published]** T. Defard, A. Setkov, A. Loesch, and R. Audigier, "PaDiM: A patch distribution modeling framework for anomaly detection and localization," in *Proc. Int. Conf. Pattern Recognit. (ICPR) Workshops*, Springer LNCS, 2021, pp. 475–489. DOI: https://doi.org/10.1007/978-3-030-68799-1_35
4. **[Published]** K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards total recall in industrial anomaly detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 14318–14328. DOI: https://doi.org/10.1109/CVPR52688.2022.01392
5. **[Published]** R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626. DOI: https://doi.org/10.1109/ICCV.2017.74
6. **[Published]** P. C. Mahalanobis, "On the generalized distance in statistics," *Proc. Nat. Inst. Sci. India*, vol. 2, no. 1, pp. 49–55, 1936.
7. **[Published]** I. T. Jolliffe, *Principal Component Analysis*, 2nd ed. New York, NY, USA: Springer, 2002.
8. **[Published]** C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," *J. Big Data*, vol. 6, no. 60, 2019. DOI: https://doi.org/10.1186/s40537-019-0197-0
9. **[Published]** I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.
10. **[Published]** K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
11. **[Published]** K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2015.
12. **[Published]** C.-L. Li, K. Sohn, J. Yoon, and T. Pfister, "CutPaste: Self-supervised learning for anomaly detection and localization," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 9664–9674. DOI: https://doi.org/10.1109/CVPR46437.2021.00954
13. **[Published]** V. Zavrtanik, M. Kristan, and D. Skočaj, "DRAEM—A discriminatively trained reconstruction embedding for surface anomaly detection," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 8330–8339. DOI: https://doi.org/10.1109/ICCV48922.2021.00822
14. **[Published]** D. Gudovskiy, S. Ishizaka, and K. Kozuka, "CFLOW-AD: Real-time unsupervised anomaly detection with localization via conditional normalizing flows," in *Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)*, 2022, pp. 98–107. DOI: https://doi.org/10.1109/WACV51458.2022.00188
15. **[Preprint]** J. Yu, Y. Zheng, X. Wang, W. Li, Y. Wu, R. Zhao, and L. Wu, "FastFlow: Unsupervised anomaly detection and localization via 2D normalizing flows," *arXiv preprint arXiv:2111.07677*, 2021. *(Note: listed as ICCV 2021 in the submitted draft; verified here as an arXiv preprint without formal proceedings publication.)* URL: https://arxiv.org/abs/2111.07677
16. **[Published]** G. Pang, C. Shen, L. Cao, and A. van den Hengel, "Deep learning for anomaly detection: A review," *ACM Comput. Surv.*, vol. 54, no. 2, pp. 1–38, 2022. DOI: https://doi.org/10.1145/3439950
17. **[Published]** J. Liu, G. Xie, J. Wang, S. Li, C. Wang, F. Zheng, and Y. Jin, "Deep industrial image anomaly detection: A survey," *Mach. Intell. Res.*, vol. 21, pp. 104–135, 2024. DOI: https://doi.org/10.1007/s11633-023-1459-z
18. **[Published]** S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 4765–4774.
19. **[Published]** O. Ledoit and M. Wolf, "A well-conditioned estimator for large-dimensional covariance matrices," *J. Multivariate Anal.*, vol. 88, no. 2, pp. 365–411, 2004. DOI: https://doi.org/10.1016/S0047-259X(03)00096-4
20. **[Published]** J. Zhang, R. Ding, M. Ban, and T. Guo, "FDSNeT: An accurate real-time surface defect segmentation network," in *Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)*, 2022, pp. 3803–3807. *(Introduces the MSD mobile screen defect dataset.)* DOI: https://doi.org/10.1109/ICASSP43922.2022.9747311
21. **[Published]** H. Han, R. Yang, S. Li, R. Hu, and X. Li, "SSGD: A smartphone screen glass dataset for defect detection," in *Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)*, 2023. DOI: https://doi.org/10.1109/ICASSP49357.2023.10096682
22. **[Published]** Y. Zou, J. Jeong, L. Pemula, D. Zhang, and O. Dabeer, "SPot-the-Difference self-supervised pre-training for anomaly detection and segmentation," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, Springer LNCS, 2022. *(Introduces the VisA industrial anomaly benchmark.)* DOI: https://doi.org/10.1007/978-3-031-20056-4_23
23. **[Published]** Z. Liu, Y. Zhou, Y. Xu, and Z. Wang, "SimpleNet: A simple network for image anomaly detection and localization," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023. Open Access: https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf
24. **[Published]** K. Batzner, L. Heckler, and R. König, "EfficientAD: Accurate visual anomaly detection at millisecond-level latencies," in *Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)*, 2024. Open Access: https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html
25. **[Published]** J. Guo, S. Lu, W. Zhang, F. Chen, H. Liao, and H. Li, "Dinomaly: The less is more philosophy in multi-class unsupervised anomaly detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025. Open Access: https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_Detection_CVPR_2025_paper.html

---

## Citation Information

If you reference this submitted manuscript or repository structure, please cite:

```bibtex
@misc{soli_refurb_anomaly_2026,
  title  = {Unified AI-Based Anomaly Detection and Decision-Intelligence System for
            Smartphone Screen Defect Classification and Hardware Anomaly Detection},
  author = {Soli, Dhana Sri and Sreenidhi, Pagidimarri and Tirumalareddy, Prathima
            and Kamala Kumari, S.},
  note   = {Submitted manuscript; software and evidence repository prepared locally},
  year   = {2026}
}
```

---

## License and Acknowledgements

- **License:** No `LICENSE` file has been selected yet. Choose an open-source license (e.g., MIT or Apache-2.0) prior to public GitHub release. Note that third-party datasets (MSD, MVTec AD) remain governed by their respective upstream licenses.
- **Acknowledgements:** We acknowledge the maintainers of the **MVTec AD** benchmark [2], the **Mobile Phone Defect Segmentation Dataset (MSD)** [20], TensorFlow/Keras, scikit-learn, and the open-source computer vision community.

---

## Faculty Requirement Audit Checklist

| Faculty requirement | README section | Evidence available | Status |
|---|---|---|---|
| Difference from existing work | [Research Gap and Difference from Existing Work](#research-gap-and-difference-from-existing-work) | 9-row verified literature comparison table (EfficientNet, PaDiM, PatchCore, CutPaste, DRAEM, CFLOW-AD, FastFlow, Grad-CAM, MSD/SSGD) | **Complete** |
| Cross-dataset experiment | [Experimental Validation and Explainable AI](#experimental-validation-and-explainable-ai) | Dataset incompatibility analysis + duplicate audit + valid 2-train/1-test/3-fold CV design (**not yet executed**) | **Planned (Protocol Documented)** |
| Explainable AI | [Explainable AI and Grad-CAM](#explainable-ai-and-grad-cam) | Genuine `scratch` Grad-CAM, bounding box, binary mask, MVTec spatial heatmap, and explicit limitations | **Partially Complete** (single-class sample archived; multi-class/error audit planned) |
| AI content improvement | Entire README | Technical, non-promotional academic prose grounded in verified paper & notebook outputs | **Complete** |
| 20–25 references | [Research References](#research-references) | **25 verified references** (24 published, 1 clearly labeled arXiv preprint; DOIs/CVF URLs verified; FastFlow venue corrected) | **Complete** |
| Experimental distinction | [Experimental Comparison and Ablation Studies](#experimental-comparison-and-ablation-studies) | Executed 3-stage mobile progression + 2-threshold MVTec ablation; external baselines & formal ablations explicitly marked `Planned Experiment` | **Partially Complete** (external baselines pending) |
| Result comparison | [Results and Comparison with Existing Research](#results-and-comparison-with-existing-research) | Exact paper Tables II–III + published MVTec AD results with explicit per-category vs. pooled protocol caveat | **Complete (Contextualized)** |
| Research novelty | [Research Novelty and Contributions](#research-novelty-and-contributions) | Defensible, non-exaggerated separation of established, implemented, proposed, and unvalidated claims | **Complete** |
| Implementation proof | [Implementation Evidence](#implementation-evidence) & [Execution and Reproducibility](#execution-and-reproducibility) | Curated `evidence/` assets, `metrics_summary.json`, `new_ml (4).ipynb`, `backend/` + `frontend/`, verified `23 passed, 1 skipped` pytest run (model weights stored externally) | **Complete (Local Artifacts)** |
# anamoly_detector
