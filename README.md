# Explainable Decision-Level Fusion of Screen-Defect Classification and Hardware Anomaly Detection for Cost-Aware Smartphone Refurbishment

**Research Repository & Implementation Documentation**

> **Authoritative Research Paper:** *Explainable Decision-Level Fusion of Screen-Defect Classification and Hardware Anomaly Detection for Cost-Aware Smartphone Refurbishment* (`IEEE_Explainable_Refurbishment_Decision.pdf`)
>
> **Authors:** Dhana Sri Soli¹, Pagidimarri Sreenidhi¹, Prathima Tirumalareddy¹, and S. Kamala Kumari²
>
> ¹ Department of Information Technology, Chaitanya Bharathi Institute of Technology, Hyderabad, Telangana, India (`solidhanasri@gmail.com`, `sreenidhipagidimarri@gmail.com`, `tprathima_it@cbit.ac.in`)
> ² Department of Computer Science and Engineering, Sir C.R. Reddy College of Engineering, India (`kamalakumari.songa@gmail.com`)

---

## Status Summary

| Component | Status | Evidence Basis |
|---|---|---|
| Fine-tuned EfficientNetB0 screen-defect classifier (4 classes: `good`, `oil`, `scratch`, `stain`) | **Implemented & Evaluated** | Paper Table II; `new_ml (4).ipynb` cells 180–220 |
| Grad-CAM visual explanation pipeline (`top_conv`, 7 × 7 × 1280) | **Implemented (Qualitative)** | Paper Eq. (1), Fig. 1; `new_ml (4).ipynb` cells 224–239; `backend/app/engine/models.py` |
| Frozen EfficientNetB0 + StandardScaler + PCA (121) + Ledoit–Wolf Mahalanobis hardware branch (MVTec AD proxy) | **Implemented & Evaluated (Proxy)** | Paper Eq. (2), Tables III–IV; `new_ml (4).ipynb` cells 258–297 |
| Spatial anomaly map calibrated by $q_{99}$ (99th percentile of normal training spatial distances) | **Implemented (Deployed Fix)** | Paper Section III-C; `backend/app/engine/artifacts.py`, `pipeline.py` |
| Per-category MVTec normality reference export script | **Implemented in Code (Not Yet Evaluated in Paper)** | Paper Section V-B; `new_ml (4).ipynb` STEP 400–403 (cells 363–366) |
| Decision-level fusion, severity normalisation, override rules & 60% repair-to-value cost guard (`Pass`/`Repair`/`Refurbish`/`Replace`) | **Implemented & Unit-Tested (Expert-Set Weights; No Decision Ground Truth)** | Paper Eqs. (3)–(5), Fig. 2, Section III-E–G; `backend/app/engine/` (`23 passed, 1 skipped` tests) |
| Five-fault audit of original research notebook | **Completed & Fixed in Deployed System** | Paper Section III-G, Fig. 2; `backend/app/engine/` |
| Stratified 5-fold CV, MSD mask Grad-CAM eval, per-category MVTec eval, LODO (MVTec AD / VisA / BTAD) | **Planned Experiment (Next Version)** | Paper Section VI (*Evaluation protocol for the next version*) |
| External baseline comparisons (ResNet, PaDiM, PatchCore, etc.) & formal ablations | **Planned Experiment** | Only notebook training stages (Table II) and threshold sweep (Table III) are executed |
| Full-stack inspection console (FastAPI + React/TypeScript) | **Implemented (Demo Mode Locally; Live Needs External Weights)** | `backend/`, `frontend/`, `run_in_colab.ipynb` |

*Note on weights, datasets, and source files:* Large trained model binaries (`.keras`, `.pkl`, `.npz`) and raw datasets are stored externally (Google Drive / Kaggle) and are **not** bundled in this repository. Repository: `https://github.com/Dhanasri92/anamoly_detector`.

---

## Table of Contents

1. [Research Overview](#research-overview)
2. [Problem Statement](#problem-statement)
3. [Research Motivation](#research-motivation)
4. [Research Gap and Difference from Existing Work](#research-gap-and-difference-from-existing-work)
5. [Research Novelty and Contributions](#research-novelty-and-contributions)
6. [System Architecture](#system-architecture)
7. [Technical Methodology](#technical-methodology)
8. [Audit of the Original Research Pipeline](#audit-of-the-original-research-pipeline)
9. [Dataset Descriptions](#dataset-descriptions)
10. [Screen-Classification Pipeline](#screen-classification-pipeline)
11. [Industrial Anomaly-Detection Pipeline](#industrial-anomaly-detection-pipeline)
12. [Explainable AI and Grad-CAM](#explainable-ai-and-grad-cam)
13. [Decision-Level Fusion, Cost Guard, and Explanation](#decision-level-fusion-cost-guard-and-explanation)
14. [Experimental Setup](#experimental-setup)
15. [Experimental Validation and Explainable AI](#experimental-validation-and-explainable-ai)
16. [Results and Comparison with Existing Research](#results-and-comparison-with-existing-research)
17. [Experimental Comparison and Ablation Studies](#experimental-comparison-and-ablation-studies)
18. [Implementation Evidence](#implementation-evidence)
19. [Installation](#installation)
20. [Execution and Reproducibility](#execution-and-reproducibility)
21. [Repository Structure](#repository-structure)
22. [Limitations](#limitations)
23. [Future Work](#future-work)
24. [Research References](#research-references)
25. [Citation Information](#citation-information)
26. [License and Acknowledgements](#license-and-acknowledgements)
27. [Faculty Requirement Audit Checklist](#faculty-requirement-audit-checklist)

---

## Research Overview

Refurbishing a used smartphone requires an **explainable, cost-aware decision**, not merely a detection: the device must **Pass**, be **Repaired**, be **Refurbished**, or be **Replaced**. Existing computer vision research detects screen defects or scores industrial anomalies, but stops at a label, bounding box, or heat map without converting heterogeneous evidence into a single explained, cost-checked action [1]–[6], [8], [12], [13], [15].

This repository implements and documents the system described in `IEEE_Explainable_Refurbishment_Decision.pdf`, built on a single design principle: **keep two visual domains separate during preprocessing, modelling, and training, and combine them only at the decision level**:

1. **Supervised Screen-Defect Classification Branch (Implemented & Evaluated):** Fine-tunes EfficientNetB0 [19] on MSD [2] RGB screen images ($224 \times 224$) across four classes—`good`, `oil`, `scratch`, and `stain`—using class-weighted training [24] and Grad-CAM [20] localisation from the $7 \times 7 \times 1280$ activations of the last convolutional layer (`top_conv`). On the held-out test split (183 images; 3 `good`), Stage C fine-tuning achieved **94.54% test accuracy**, **0.790 macro-F1**, and **0.947 weighted F1**.
2. **One-Class Hardware Anomaly-Detection Branch (Implemented & Evaluated on Proxy Data):** Maps images through a frozen ImageNet EfficientNetB0 [19] to a $7 \times 7 \times 1280$ feature map, standardises the spatial mean $f \in \mathbb{R}^{1280}$, projects via PCA onto $p = 121$ components (**95.0%** retained variance), and scores deviations with squared Mahalanobis distance using a Ledoit–Wolf shrinkage covariance estimate $\hat{\Sigma}$ [18] fitted on the 3,629 normal training images of MVTec AD [8]. The pooled model achieved **0.681 ROC-AUC** and **0.867 PR-AUC** (anomaly prevalence 0.729); at the deployed fine-tuned threshold ($\theta = 194.5$, exact `194.47`), it reached **0.842 precision**, **0.462 recall**, **0.597 F1**, and **0.614 balanced accuracy**.
3. **Explainable Decision-Level Fusion Layer (Implemented & Audited; Expert-Set Parameters):** Maps both branches onto a common severity scale $s_{\text{scr}}, s_{\text{hw}} \in [0, 1]$ (Eqs. (3)–(4)), fuses them into $u$ (Eq. (5)), applies three explicit override rules (including a **60% repair-to-value cost guard**), attaches review flags, and delivers explanations at three levels (*Where*, *How much*, *Why*) with human-in-the-loop feedback [23]. Five faults found in the original research notebook are audited and corrected in the deployed system (Section III-G of the paper).

**Critical Scope Statement:** MVTec AD is used strictly as an **industrial proxy** and does not establish generalisation to internal smartphone hardware faults. Fusion weights, severity bands, and cost schedules are set by expert judgement; **there is no ground-truth dataset of refurbishment decisions against which the decision layer can currently be scored**.

---

## Problem Statement

Automated inspection for cost-aware smartphone refurbishment must solve three coupled problems [1]:

1. **Heterogeneous Defect Regimes:** Visible screen-surface defects (`oil`, `scratch`, `stain`) fit a supervised classification taxonomy, whereas unexpected hardware abnormalities lack exhaustive defect labels and require one-class normality modelling.
2. **Incompatible Output Scales and Semantics:** Softmax class probabilities $p$ and squared Mahalanobis distances $d(x)$ differ in meaning and numerical scale. Combining them without common severity normalisation obscures branch-level failure modes—and faulty label-to-score mappings (as in the original notebook, Section III-G) can silently collapse `Low` and `Critical` damage to zero.
3. **Economic Viability, Class Imbalance, and Auditability:** Choosing an action depends on more than defect class: an oil film is cleaned, a deep scratch may require display replacement, and a repair costing $\ge 60\%$ of device value is uneconomic. Severe imbalance (`good` has only 20 images; 3 in test) makes aggregate accuracy misleading, while test-chosen anomaly thresholds inflate reported results [25].

---

## Research Motivation

Manual grading of returned smartphones is subjective and labour-intensive, hindering scalable circular-economy refurbishment. Purely supervised detectors miss unfamiliar anomalies and lack repair-cost reasoning; purely unsupervised industrial anomaly detectors output distance scores or heat maps without actionable screen-defect labels or rule traces. Keeping heterogeneous evidence separate until an explainable, cost-aware decision layer allows engineers to verify *where* the evidence lies, *how much* each factor contributed, and *why* the recommended action was chosen—and to override or correct decisions through a feedback loop [23].

---

## Research Gap and Difference from Existing Work

Prior work provides strong detectors for screen defects [2]–[6] and industrial anomalies [7]–[17], as well as saliency explanations [20]–[22]. As shown in Table I of the paper, **our novelty lies in the decision layer, not in a new detector**.

### Scope Comparison (Paper Table I + Extended Literature Context)

| Work / Approach | Main methodology | Screen defects | Hardw. anomaly | Explanation | Severity | Action | Cost check | Human review | Limitation / Our research distinction |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Screen-defect nets** (Zhang et al. [2], Akgül [3], Liang et al. [4], Cao et al. [5]) | Real-time segmentation (FDSNeT), modified YOLO, spatial graph reasoning, CNN–Transformer fusion on MSD | ✓ | – | – | – | – | – | – | Stop at pixel masks or bounding boxes; require pixel/box labels and omit actions, costs, and hardware anomalies. Our branch uses image-level labels with Grad-CAM and feeds a decision layer. |
| **SSGD benchmark** (Han et al. [6]) | Smartphone screen-glass dataset (7 defect types) | ✓ (dataset) | – | – | – | – | – | – | Dedicated glass-defect benchmark; does not integrate anomaly scoring or refurbishment decision logic. |
| **Mohandas et al.** [1] | YOLO & Mask R-CNN defect detection and grading on returned smartphones | ✓ | – | – | ✓ | – | – | – | Closest application to ours, but outputs a graded detection rather than a fused action with cost guard and three-level explanation. |
| **Gaussian AD** (Rippel et al. [12]) | Multivariate Gaussian on pre-trained EfficientNet features + Mahalanobis distance (per-category) | – | ✓ | – | – | – | – | – | Per-category MVTec ROC-AUC 95.8% (EfficientNet-B4); our pooled EfficientNetB0 + PCA 121 model follows the same Gaussian family with Ledoit–Wolf shrinkage [18] and adds decision fusion. |
| **PaDiM** (Defard et al. [13]) | Patch-position multivariate Gaussian + Mahalanobis distance | – | ✓ | map | – | – | – | – | Per-category ROC-AUC 95.3%; models anomaly maps only without screen-defect classification or refurbishment decisions. |
| **SPADE** (Cohen & Hoshen [14]) | $k$-NN on deep pyramid pre-trained feature correspondences | – | ✓ | map | – | – | – | – | Per-category ROC-AUC 85.5%; nearest-neighbour retrieval overhead, no decision/cost layer. |
| **PatchCore** (Roth et al. [15]) | Coreset-subsampled patch feature memory bank + nearest-neighbour scoring | – | ✓ | map | – | – | – | – | Per-category ROC-AUC 99.1%; requires memory-bank storage/retrieval and stops at anomaly detection. |
| **CutPaste** (Li et al. [16]) | Self-supervised cut-and-paste augmentation + density estimation | – | ✓ | map | – | – | – | – | Per-category ROC-AUC 95.2%; synthetic anomalies may miss real contamination; no decision layer. |
| **DRÆM** (Zavrtanik et al. [17]) | Discriminatively trained reconstruction + segmentation with synthetic anomalies | – | ✓ | map | – | – | – | – | Per-category ROC-AUC 98.0%; requires per-category reconstruction training; no refurbishment action mapping. |
| **VT-ADL** (Mishra et al. [10]) | Vision Transformer + Gaussian mixture density estimation (BTAD benchmark) | – | ✓ | map | – | – | – | – | Industrial anomaly benchmark/method; used in our planned leave-one-dataset-out protocol alongside VisA [9]. |
| **Grad-CAM** (Selvaraju et al. [20]) | Gradient-weighted class activation mapping on final conv layer | – | – | map | – | – | – | – | Coarse $7 \times 7$ map; must be checked for faithfulness [21] and serves distinct audiences [22]. Here it drives affected area $a_s$ in Eq. (3) and is paired with $q_{99}$-calibrated map $D$. |
| **This work** | Fine-tuned EfficientNetB0 + Grad-CAM; frozen EfficientNetB0 + PCA(121) + Ledoit–Wolf Mahalanobis; Eqs. (3)–(5) decision layer | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **Distinction:** Keeps heterogeneous domains separate until an explained, cost-checked decision layer. **Open gap:** Pooled MVTec reference (0.681 ROC-AUC), 3-sample `good` test class, and no decision-level ground truth. |

### What Existing Work Does vs. What Evidence We Still Need

- **Already addressed in literature:** Pixel/box screen-defect detection [2]–[6], smartphone grading [1], high-AUROC per-category industrial anomaly detection [12]–[17], saliency attribution and sanity checks [20]–[22], human-in-the-loop learning [23], class-balanced re-weighting [24], and leakage awareness [25].
- **Implemented here:** Dual domain-separated EfficientNetB0 branches [19], Grad-CAM + $q_{99}$-calibrated spatial Mahalanobis maps, Eqs. (3)–(5) severity fusion, override rules, 60% cost guard, review flags, 3-level explanations, FastAPI + React console, and correction of five original notebook faults.
- **Required for stronger claims:** Per-category MVTec evaluation (image- and pixel-level ROC-AUC), Grad-CAM IoU against MSD pixel masks, stratified 5-fold CV on MSD, leave-one-dataset-out transfer over MVTec AD / VisA [9] / BTAD [10], external baseline runs, and technician-labelled decision ground truth.

---

## Research Novelty and Contributions

Consistent with Section I and Section VI of the paper, we separate established capabilities, implemented contributions, and remaining gaps:

### Established Capabilities (Prior Literature)
- Compound-scaled CNN feature extraction and classification (EfficientNet [19]).
- Multivariate Gaussian / Mahalanobis normality modelling on pre-trained features [12], [13] with Ledoit–Wolf shrinkage covariance [18].
- Grad-CAM visual attribution [20], faithfulness auditing [21], XAI framing [22], and human-in-the-loop learning [23].
- Class-imbalance re-weighting [24] and leakage-free evaluation standards [25].

### Implemented Contributions (Paper Section I)
1. **Decision-level fusion of heterogeneous defect evidence:** Maps a supervised 4-class screen classifier and a one-class normality model onto a common $[0, 1]$ severity scale and converts them to `Pass`, `Repair`, `Refurbish`, or `Replace` via weighted fusion (Eq. (5)), explicit override rules, a 60% repair-to-value cost guard, and review flags.
2. **Explanations at three levels:** *Where* (Grad-CAM [20] + $q_{99}$-calibrated spatial Mahalanobis map $D$), *How much* (components of Eqs. (3)–(4)), and *Why* (rule trace listing band, overrides, and cost lines vs. value limit), plus optional LLM/template reporting and engineer verdict logging [23].
3. **Audit of the research pipeline:** Identifies and fixes five faults in `new_ml (4).ipynb`—two of which scored `Low` and `Critical` screen damage as `0.0` or collapsed actions so plain `Repair` was unreachable (Section III-G, Fig. 2).
4. **Transparent evaluation of both branches:** Reports per-class, macro, weighted, and threshold-free metrics across training stages (Table II) and thresholds (Table III), explicitly flagging test-threshold optimism [25] and comparing fairly with published methods (Table IV).

### Modularity Benefit
Keeping both domains separate until the decision layer means either branch can be swapped for a stronger model—e.g., a segmentation network such as FDSNeT [2] for screens or PatchCore [15] for components—without retraining the other branch or modifying Eqs. (3)–(5).

### Remaining Research Gaps
- Expert-set fusion weights ($w_s, w_h$), severity bands, and cost lines have **no ground-truth refurbishment decision dataset** for empirical scoring or calibration.
- MVTec AD is an industrial proxy, not real smartphone internal hardware, and its pooled reference limits ROC-AUC to `0.681`.
- The `good` screen class has only 20 images (3 in test), yielding unstable metrics.

---

## System Architecture

The Mermaid diagram below mirrors Fig. 1 of `IEEE_Explainable_Refurbishment_Decision.pdf`, separating the two independently trained visual branches from the decision layer and output review workflow.

```mermaid
flowchart LR
    subgraph SB ["Screen branch · supervised, MSD (good / oil / scratch / stain)"]
        direction LR
        S0["screen photo<br/>(224 x 224 RGB)"] --> S1["EfficientNetB0<br/>(fine-tuned)"]
        S1 --> S2["softmax p<br/>(4 classes)"]
        S1 --> S3["Grad-CAM (Eq. 1)<br/>-> area a_s (%)"]
        S2 --> S4["s_scr in [0, 1] (Eq. 3)<br/>tau_c * (0.8 min(1, a_s/60) + 0.2 p)"]
        S3 --> S4
    end

    subgraph HB ["Hardware branch · one-class, MVTec AD normal images"]
        direction LR
        H0["component photo<br/>(224 x 224 RGB)"] --> H1["EfficientNetB0<br/>(frozen, 7x7x1280)"]
        H1 --> H2["StandardScaler + PCA 121<br/>Mahalanobis d(x) (Eq. 2)"]
        H2 --> H3["spatial map D vs. q_99<br/>-> area a_h, D_max"]
        H2 --> H4["s_hw in [0, 1] (Eq. 4)<br/>area, intensity, r = d(x)/theta"]
        H3 --> H4
    end

    subgraph DL ["Decision layer (implemented; expert-set parameters)"]
        direction TB
        D1["Weighted fusion (Eq. 5)<br/>u = (w_s s_scr + w_h s_hw) / (w_s + w_h)<br/>w_s = 0.6, w_h = 0.4"]
        D2["Action bands on u<br/>Pass < 0.10 | Repair < 0.35<br/>Refurbish < 0.65 | Replace >= 0.65"]
        D3["Override rules & cost guard<br/>finding present -> no Pass<br/>Critical branch -> Replace<br/>cost >= 60% value -> Replace<br/>review: conf < 0.60, good, score ~ theta"]
        D1 --> D2 --> D3
    end

    subgraph OUT ["Output & Human Oversight"]
        direction TB
        O1["Action + Rule trace<br/>(band · overrides · cost)"]
        O2["Evidence<br/>(heat maps & masks)"]
        O3["Report<br/>(LLM or template)"]
        O4["Engineer verdict<br/>(approve · correct · reject)"]
        O1 --> O4
        O2 --> O4
        O3 --> O4
    end

    S4 --> D1
    H4 --> D1
    D3 --> O1
    S3 -.-> O2
    H3 -.-> O2
    O4 -.->|"feedback"| DL

    classDef screen fill:#e6f0fa,stroke:#2b6cb0,stroke-width:1.5px,color:#1a202c;
    classDef hardw fill:#fef0e6,stroke:#c05621,stroke-width:1.5px,color:#1a202c;
    classDef dec fill:#e6f7ed,stroke:#276749,stroke-width:1.5px,color:#1a202c;
    classDef out fill:#f7fafc,stroke:#4a5568,stroke-width:1.5px,color:#1a202c;

    class S0,S1,S2,S3,S4 screen;
    class H0,H1,H2,H3,H4 hardw;
    class D1,D2,D3 dec;
    class O1,O2,O3,O4 out;
```

*Corresponding paper figure:* Fig. 1 of `IEEE_Explainable_Refurbishment_Decision.pdf`. The thumbnails inside Fig. 1 are genuine notebook outputs archived in this repository (`evidence/explainability/gradcam_scratch_sample.png`, `evidence/anomaly_detection/mvtec_sample_bottle_good.png`, and `evidence/anomaly_detection/mvtec_localization_heatmap.png`).

---

## Technical Methodology

All numbered equations **(1)–(5)** below match `IEEE_Explainable_Refurbishment_Decision.pdf` verbatim in mathematical formulation and symbol notation.

### 1. Screen-Defect Classification & Grad-CAM — Equation (1)

Given an RGB screen image $x \in \mathbb{R}^{224 \times 224 \times 3}$ and four-class label set $\mathcal{C} = \{\text{good}, \text{oil}, \text{scratch}, \text{stain}\}$ ($K = 4$), the fine-tuned EfficientNetB0 [19] emits logits $y_k$ converted to Softmax probabilities $p_k$:

$$
p_k = P(y = k \mid x) = \frac{\exp(y_k)}{\sum_{j=1}^{K} \exp(y_j)}, \qquad c = \arg\max_{k \in \mathcal{C}} p_k
$$

*(Non-conflicting implementation equation retained from earlier documentation; aligns with paper Section III-B.)*

For an image $x$ with predicted class $c$, class score $y_c$, and the $7 \times 7 \times 1280$ activations $A^k$ of the last convolutional layer (`top_conv`), Grad-CAM [20] gives:

$$
L_c = \mathrm{ReLU}\left(\sum_k \alpha_k^c A^k\right), \qquad \alpha_k^c = \frac{1}{49}\sum_{i,j}\frac{\partial y_c}{\partial A_{ij}^k} \qquad \mathrm{(1)}
$$

$L_c$ is normalised to $[0, 1]$, upsampled to the image size, and thresholded at $0.5$. Morphological opening and closing clean the mask, and connected components give defect regions and the affected area $a_s$ in percent.

### 2. Hardware Anomaly Scoring (PCA + Mahalanobis) — Equation (2)

A frozen ImageNet EfficientNetB0 [19] maps an input image $x \in \mathbb{R}^{224 \times 224 \times 3}$ to a $7 \times 7 \times 1280$ feature map. Its spatial mean $f \in \mathbb{R}^{1280}$ is standardised and projected by PCA onto $p = 121$ components, retaining **95.0%** of the variance of the training features (`0.9500592` exact in notebook cell 271). With the mean $\mu$ and Ledoit–Wolf shrinkage covariance $\hat{\Sigma}$ [18] of the projected training features, the image anomaly score is the squared Mahalanobis distance:

$$
d(x) = (z - \mu)^{\top}\hat{\Sigma}^{-1}(z - \mu), \qquad z = P\left((f - m) \oslash \sigma\right) \qquad \mathrm{(2)}
$$

where $m$, $\sigma$, and $P$ are the scaler and PCA parameters, and $\oslash$ denotes element-wise division. *(Implementation note: `scikit-learn`'s `PCA.transform` also subtracts the fitted PCA mean $\mu_{\mathrm{PCA}}$ before multiplying by $P$, which is approximately zero for the global training vectors after `StandardScaler`, and non-zero only if uncentred spatial vectors are projected.)* The same model scores each of the 49 spatial feature vectors, yielding a $7 \times 7$ anomaly map $D$. A spatial location is anomalous only if it exceeds $q_{99}$, the 99th percentile of spatial distances on normal training images; this calibration avoids min-max normalisation that flags a region of every image (even a normal one) as anomalous. An image is anomalous if $d(x) > \theta$.

### 3. Severity Normalisation — Equations (3) and (4)

Both branch outputs are mapped to $[0, 1]$. For a screen defect of type $c$ with confidence $p$ and affected area $a_s$ (in percent):

$$
s_{\mathrm{scr}} = \tau_c \left(0.8 \min(1, a_s / 60) + 0.2 p\right) \qquad \mathrm{(3)}
$$

with type factors $\tau_c = 1.0$ for `scratch`, $0.80$ for `stain`, and $0.55$ for `oil`, encoding that a scratch is permanent while oil can be cleaned; a `good` screen scores $0$.

For a hardware image with anomalous area $a_h$ (in percent), peak spatial distance $D_{\max}$, and score ratio $r = d(x)/\theta$:

$$
\begin{aligned}
s_{\mathrm{hw}} &= 0.40 \min\left(1, \frac{a_h}{30}\right) + 0.35 \min\left(1, \frac{D_{\max}}{3 q_{99}}\right) \\
                  &\quad + 0.25 \min\left(1, \frac{r}{3}\right) \qquad \mathrm{(4)}
\end{aligned}
$$

capped below $0.10$ when $d(x) \le \theta$. Both scores share the severity level bands:

| Severity level | Score range |
|---|---|
| `None` | $< 0.10$ |
| `Low` | $[0.10, 0.30)$ |
| `Moderate` | $[0.30, 0.60)$ |
| `High` | $[0.60, 0.80)$ |
| `Critical` | $\ge 0.80$ |

### 4. Weighted Decision-Level Fusion — Equation (5)

The unified severity score is:

$$
u = \frac{w_s s_{\mathrm{scr}} + w_h s_{\mathrm{hw}}}{w_s + w_h}, \qquad w_s = 0.6, \quad w_h = 0.4 \qquad \mathrm{(5)}
$$

where a branch that was not run is left out and the remaining weight is renormalised to $1.0$. The base action is mapped from $u$ via:

$$
\mathrm{Action}(u) = \begin{cases}
\mathrm{Pass}, & u < 0.10 \\
\mathrm{Repair}, & 0.10 \le u < 0.35 \\
\mathrm{Refurbish}, & 0.35 \le u < 0.65 \\
\mathrm{Replace}, & u \ge 0.65
\end{cases}
$$

Three explicit override rules are then applied and logged in the rule trace:
1. **Finding floor:** A detected screen defect (`predicted_class != "good"`) or hardware anomaly ($d(x) > \theta$) cannot `Pass` (escalated to at least `Repair`).
2. **Critical override:** A `Critical` branch forces `Replace`, so severe damage is never averaged away by the other branch.
3. **Repair-to-value cost guard:** Work items for the chosen action (parts + labour) are priced against device value; if the total reaches **$\ge 60\%$** of the device value, the action becomes `Replace`.

Finally, the inspection is **flagged for human review** when screen confidence $p < 0.60$, when the screen is predicted `good` (the weakest class), or when the hardware score lies within **$\pm 10\%$** of $\theta$ (or when running in demo mode).

### Algorithm 1: End-to-End Explainable Inspection Workflow

1. Preprocess the screen image and/or hardware component image independently ($224 \times 224$ RGB).
2. **Screen branch:** Run fine-tuned EfficientNetB0 → predicted class $c$, probability vector $p$, Grad-CAM map $L_c$ (Eq. (1)), cleaned mask, affected area $a_s$, and normalised severity $s_{\text{scr}}$ (Eq. (3)).
3. **Hardware branch:** Run frozen EfficientNetB0 → standardise → PCA ($p = 121$) → squared Mahalanobis score $d(x)$ (Eq. (2)), $7 \times 7$ spatial map $D$ vs. $q_{99}$, affected area $a_h$, peak $D_{\max}$, and normalised severity $s_{\text{hw}}$ (Eq. (4)).
4. **Decision layer:** Compute unified score $u$ (Eq. (5)), assign base action band, apply finding-floor, critical-override, and 60% cost-guard rules, and attach review flags.
5. **Output & feedback:** Return action, rule trace, heat maps/masks, severity components, structured LLM/template report, and accept engineer verdict (`approved` / `corrected` / `rejected`).

---

## Audit of the Original Research Pipeline

While building the deployed decision layer from `new_ml (4).ipynb`, five concrete faults were discovered and corrected (paper Section III-G, Fig. 2):

| # | Fault in original notebook | Effect on predictions / decisions | Fix in deployed system (`backend/app/engine/`) |
|---|---|---|---|
| 1 | **Unreachable severity rule** | For scratches, `elif area >= 50` followed `if area >= 30`, so a scratch could never be `Critical`. | Continuous score $s_{\text{scr}}$ (Eq. (3)); no ordering trap. |
| 2 | **Label mismatch before fusion** | Normaliser mapped `Good / Mild / Moderate / High`, while severity emitted `None / Low / Moderate / High / Critical` — so **both `Low` and `Critical` screen damage scored `0.0`**. | Both branches emit continuous numeric scores in $[0, 1]$ directly (Eqs. (3)–(4)). |
| 3 | **Double centring** | Final notebook scoring cells subtracted the mean manually before calling `LedoitWolf.mahalanobis`, which subtracts it again — unlike the scores $\theta$ was calibrated on. | Single centring in `Reference.distance()` (`artifacts.py`), checked against `scikit-learn` in unit tests. |
| 4 | **Min-max anomaly maps** | Normalising each spatial map to its own min–max range marked some region of every image, even a normal one, as anomalous. | Calibrated against $q_{99}$ (99th percentile of normal training spatial distances); empty maps are possible for normal images. |
| 5 | **Collapsed actions** | Every unified score $< 0.70$ returned `Refurbish` and $\ge 0.70$ returned the combined label `Repair/Replace`; a plain `Repair` was unreachable. | Four distinct action bands (`Pass`, `Repair`, `Refurbish`, `Replace`) plus explicit override rules and cost guard. |

Faults 1, 2, and 5 directly alter decisions (illustrated in paper Fig. 2); faults 3 and 4 alter anomaly scores and affected-area estimates.

---

## Dataset Descriptions

### Dataset 1: Smartphone Screen Defect Dataset (MSD)

- **Source:** Mobile Phone Defect Segmentation Dataset (MSD, introduced by Zhang et al., ICASSP 2022 [2]; Kaggle mirror: `girish17019/mobile-phone-defect-segmentation-dataset`).
- **Total Labeled Images Used:** **1,220** RGB images resized to $224 \times 224$.
- **Class Distribution (Severe Imbalance):**

| Class | Total Images | Test Support | Share of Total |
|---|---:|---:|---:|
| `good` | 20 | 3 | 1.6% |
| `oil` | 400 | 60 | 32.8% |
| `scratch` | 400 | 60 | 32.8% |
| `stain` | 400 | 60 | 32.8% |
| **Total** | **1,220** | **183** | **100.0%** |

- **Split Provenance Note:** Both the authoritative paper (Section III-A) and the CSV splits loaded during model training (`new_ml (4).ipynb` cell 181: `train.csv`, `validation.csv`, `test.csv`) give **854 / 183 / 183** (train / validation / test). An earlier split-creation cell in the notebook (cell 112) printed `853 / 184 / 183`; both keep the identical 183-image test set (3 `good`, 60 `oil`, 60 `scratch`, 60 `stain`).
- **Corruption & Duplicate Audit (`new_ml (4).ipynb` cells 38–48):** Scanning all 2,420 files (images + accompanying pixel masks) detected **1 exact duplicate** and **289 perceptual-hash duplicate pairs**.

| ![MSD sample images](evidence/classification/mobile_dataset_samples.png) | ![MSD reference defect masks](evidence/classification/mobile_defect_masks.png) |
|:---:|:---:|
| *Genuine notebook output (cell 127): sample images from the MSD screen dataset.* | *Genuine notebook output (cell 26): sample reference defect masks accompanying MSD.* |

### Dataset 2: MVTec AD (Industrial Proxy)

- **Source:** Bergmann et al., CVPR 2019 [7] / IJCV 2021 [8] (Kaggle mirror: `ipythonx/mvtec-ad`).
- **Role:** **Industrial anomaly-detection proxy** — 15 object and texture categories (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`). Does **not** contain internal smartphone components.
- **Official Split Preserved:**

| Split | Normal (`good`) | Anomalous | Total |
|---|---:|---:|---:|
| Training (reference fitting only) | 3,629 | 0 | 3,629 |
| Test (evaluation only) | 467 | 1,258 | 1,725 |
| **Total** | **4,096** | **1,258** | **5,354** |

- **Per-Category Training Counts (`new_ml (4).ipynb` cell 259):** `hazelnut` (391), `screw` (320), `carpet` (280), `pill` (267), `grid` (264), `wood` (247), `leather` (245), `zipper` (240), `tile` (230), `cable` (224), `metal_nut` (220), `capsule` (219), `transistor` (213), `bottle` (209), `toothbrush` (60).
- **Duplicate Audit (`new_ml (4).ipynb` cells 38, 47):** Scanning 6,612 files (images + ground-truth masks) found **0 exact duplicates** and **563 perceptual-hash duplicate pairs** (common in repetitive industrial textures/aligned object captures).

| ![MVTec AD multi-category samples](evidence/anomaly_detection/mvtec_dataset_samples.png) | ![MVTec AD bottle good sample](evidence/anomaly_detection/mvtec_sample_bottle_good.png) |
|:---:|:---:|
| *Genuine notebook output (cell 27): representative samples and masks from MVTec AD.* | *Genuine notebook output (cell 263): normal reference sample (`bottle/good`).* |

---

## Screen-Classification Pipeline

Implemented in `new_ml (4).ipynb` (cells 180–220) and wrapped in `backend/app/engine/models.py` (`LiveMobileBranch`):

- **Input & Augmentation (`mobile_augmentation`, cell 188):** $224 \times 224 \times 3$ RGB (raw `[0, 255]` float32 passed to EfficientNetB0's internal rescaling); training-time `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.10, 0.10)`, `RandomContrast(0.10)`.
- **Architecture (`MobileDefectEfficientNetB0`, cell 191):**
  - `EfficientNetB0` [19] (ImageNet weights, `include_top=False`)
  - `GlobalAveragePooling2D` → `Dropout(0.30)` → `Dense(128, ReLU)` → `Dropout(0.30)` → `Dense(4, Softmax)`
- **Three Training Stages Reported in Paper Table II:**
  - **Stage A (frozen, cells 142, 155–156):** Frozen backbone, `Adam(1e-3)`, balanced sklearn class weights `{good: 15.23, oil: 0.76, scratch: 0.76, stain: 0.76}` [24].
  - **Stage B (re-weighted, cells 196, 198, 200):** Frozen backbone, adjusted class weights `{good: 5.0, oil: 1.0, scratch: 1.0, stain: 1.0}`; best validation accuracy **96.18%** (`0.96175`).
  - **Stage C (fine-tuned, cells 206–217):** Unfroze `block7a_*` through top layers; `Adam(1e-5)`, `EarlyStopping` + `ReduceLROnPlateau` + `ModelCheckpoint` monitoring `val_accuracy`; best validation accuracy **96.18%** (`0.96175`, `val_loss = 0.1219` at epoch 1; early stopped at epoch 4; weights restored from epoch 1; checkpoint size 26.78 MB).
- **Saved Artifact (external):** `FINAL_mobile_defect_classifier.keras`

![Augmented mobile screen training samples](evidence/classification/mobile_augmented_samples.png)
*Genuine notebook output (cell 134): example augmented screen-defect training images.*

---

## Industrial Anomaly-Detection Pipeline

Implemented in `new_ml (4).ipynb` (cells 258–297) and wrapped in `backend/app/engine/models.py` (`LiveHardwareBranch`):

1. **Frozen Feature Extraction:** ImageNet-pretrained `EfficientNetB0(include_top=False)` [19] extracts a $7 \times 7 \times 1280$ feature tensor per $224 \times 224 \times 3$ image. Its spatial mean yields $f \in \mathbb{R}^{1280}$; flattening the grid yields 49 spatial vectors per image (177,821 spatial vectors across the 3,629 normal training images).
2. **Standardisation:** `StandardScaler` fitted on the 3,629 training global vectors (`mean ≈ 0`, `std ≈ 1.0`, zero NaN/Inf) gives parameters $(m, \sigma)$ reused for test images and spatial vectors.
3. **PCA Dimensionality Reduction:** `PCA` projects 1280 → $p = 121$ components, retaining **95.0%** variance (`0.9500592` exact; top-10 ratios: 0.131, 0.089, 0.077, 0.070, 0.064, 0.063, 0.059, 0.057, 0.045, 0.042).
4. **Shrinkage Covariance & Mahalanobis Scoring:** `LedoitWolf` [18] covariance $\hat{\Sigma}$ is fitted **pooled across all 15 MVTec categories** in 121-D PCA space (training distances: min 12.61, median 99.94, mean 115.94, max 721.89, std 83.15). A separate spatial reference (`spatial_ref`) is fitted on the 177,821 projected training spatial vectors.
5. **Thresholds Evaluated (Paper Table III):**
   - **Threshold 1 (normal training data only):** 99th percentile of training distances = **369.2** (`369.2108`; 1.02% training exceedance).
   - **Threshold 2 (coarse test F1 search, optimistic [25]):** 70th percentile of test scores = **243.8** (`243.8316`).
   - **Threshold 3 (fine test F1 search, deployed, optimistic [25]):** 60th percentile of test scores = **194.5** (`194.4695`).
6. **Per-Category Upgrade Path (Code Only; Evaluation Planned):** `new_ml (4).ipynb` STEP 402–403 fits per-category references (selected by user or nearest category centroid) and exports plain NumPy arrays (`mvtec_bundle.npz`) without sklearn pickles. Its empirical evaluation is part of the next-version protocol (paper Section VI).

---

## Explainable AI and Grad-CAM

### Three Levels of Explanation (Paper Section III-F)

Explanations in this system are **functional inputs**, not decoration: the Grad-CAM and spatial maps directly compute the affected areas $a_s$ and $a_h$ entering Eqs. (3)–(4), so a visibly wrong map allows the engineer to reject the decision.

1. **Where:** Grad-CAM map $L_c$ (Eq. (1), `efficientnetb0/top_conv`) and $q_{99}$-calibrated spatial Mahalanobis map $D$ are displayed as separate overlay layers with cleaned masks and bounding boxes.
2. **How much:** Each numeric component of Eqs. (3)–(4) (affected area, confidence, type factor $\tau_c$, peak intensity $D_{\max}/q_{99}$, score ratio $r = d(x)/\theta$) is reported alongside the severity level.
3. **Why:** The rule trace records the base band on $u$, every override rule fired, and the itemised cost lines compared against the 60% device-value guard. An LLM (or fixed template when no LLM key is configured) writes a structured engineer-facing report without adding unmeasured facts.

### How Grad-CAM Heat Maps Are Generated
1. Build a sub-model exposing `efficientnetb0/top_conv` ($7 \times 7 \times 1280$) and backbone output (`new_ml (4).ipynb` cell 224; `backend/app/engine/models.py`).
2. Forward-pass under `tf.GradientTape()` and record class logit/score $y_c$.
3. Global-average-pool gradients $\partial y_c / \partial A_{ij}^k$ over the $7 \times 7 = 49$ positions to obtain $\alpha_k^c$.
4. Apply Eq. (1), normalise $L_c$ to $[0, 1]$, upsample to image size, threshold at $0.5$, apply morphological opening/closing, and extract connected components ($a_s$ in %).

### Actual Grad-CAM and Spatial Anomaly Map Visualizations

| ![Grad-CAM scratch overlay](evidence/explainability/gradcam_scratch_sample.png) | ![Grad-CAM bounding box](evidence/explainability/gradcam_bbox_localization.png) | ![Grad-CAM binary mask](evidence/explainability/gradcam_defect_mask.png) |
|:---:|:---:|:---:|
| *Genuine notebook output (cell 230; paper Fig. 1 thumbnail): Grad-CAM overlay for `scratch` (100.00% Softmax confidence).* | *Genuine notebook output (cell 238): approximate bounding box derived from thresholded Grad-CAM (`area = 28.63%`).* | *Genuine notebook output (cell 239): binary activation mask (`GRADCAM_THRESHOLD = 0.50`).* |

| ![MVTec spatial anomaly heatmap](evidence/anomaly_detection/mvtec_localization_heatmap.png) | ![MVTec post-processed localization](evidence/anomaly_detection/mvtec_localization_postprocessed.png) |
|:---:|:---:|
| *Genuine notebook output (cell 295; paper Fig. 1 thumbnail): spatial Mahalanobis anomaly heat map on MVTec AD `bottle/broken_large/000.png`.* | *Genuine notebook output (cell 347): post-processed anomaly localisation overlay (note: `broken_large/000.png` global score 157.32 < 194.47 in cell 355).* |

### Explicit Limitations of Grad-CAM & Explainability
- **Coarse spatial resolution:** `top_conv` is $7 \times 7$ on a $224 \times 224$ input (each cell covers $32 \times 32$ pixels), so affected-area percentages $a_s$ are approximate and cannot trace exact hairline boundaries.
- **Faithfulness must be checked:** As highlighted by Adebayo et al. [21] and discussed in paper Section VI, saliency maps are not proof of causal reasoning and should be sanity-checked and benchmarked against ground-truth masks (MSD pixel masks).
- **Audience & mask suppression:** Explanations serve distinct stakeholder needs [22]; for predicted `good` screens, Grad-CAM reflects background context rather than damage, so the backend explicitly suppresses the defect mask when `predicted_class == "good"`.
- **Single-sample archive:** Only a `scratch` Grad-CAM example is archived from the executed notebook; multi-class and error-case Grad-CAM audits against MSD masks remain planned (Section VI).

---

## Decision-Level Fusion, Cost Guard, and Explanation

> **Status:** Implemented and unit-tested in `backend/app/engine/` (`severity.py`, `fusion.py`, `cost.py`, `recommendations.py`, `explain.py`), with all five notebook faults corrected (Section III-G). However, **fusion weights, severity bands, and cost values are set by expert judgement and lack a ground-truth refurbishment decision dataset for empirical scoring**.

### Default Editable Parameters (`backend/app/config.py`)

- **Screen type factors (Eq. (3)):** `scratch = 1.00`, `stain = 0.80`, `oil = 0.55` (`area_full_scale = 60.0%`, `area_weight = 0.80`, `confidence_weight = 0.20`).
- **Hardware normalisation (Eq. (4)):** `area_full_scale = 30.0%`, `intensity_full_scale = 3.0`, `ratio_full_scale = 3.0`, weights `0.40 / 0.35 / 0.25`; capped `< 0.10` when $d(x) \le \theta$.
- **Fusion & action bands (Eq. (5)):** $w_s = 0.60$, $w_h = 0.40$; `Pass < 0.10`, `Repair < 0.35`, `Refurbish < 0.65`, `Replace >= 0.65`.
- **Override & review rules:** No `Pass` if defect/anomaly detected; `Critical` branch forces `Replace`; repair-to-value cost guard at **60%** of device value (`device_value_default = 300 USD`, `labor_rate_per_hour = 40 USD/h`); review flagged if confidence `< 0.60`, screen predicted `good`, or score within `±10%` of $\theta$.
- **Settings snapshot:** Every stored inspection persists the exact rules snapshot it was decided with.

### Worked Example from Paper Section V-C

On the archived notebook `scratch` test image (confidence $p = 1.00$, Grad-CAM affected area $a_s = 28.63\%$):

$$
s_{\mathrm{scr}} = 1.0 \cdot \left(0.8 \cdot \frac{28.63}{60} + 0.2 \cdot 1.00\right) = 0.582 \quad (\mathrm{Moderate})
$$

With only the screen branch evaluated, $u = 0.582 \in [0.35, 0.65) \Rightarrow$ **Refurbish**. Its work items (screen polishing, panel inspection, standard refurbishment, functional test) total **127 USD**, below the 60% guard of **180 USD** for a **300 USD** device, so `Refurbish` stands and the rule trace logs every step.

---

## Experimental Setup

| Aspect | Screen Classification Branch | Industrial Anomaly-Detection Branch |
|---|---|---|
| Dataset | MSD [2] (1,220 labeled RGB images) | MVTec AD [8] (3,629 normal train / 1,725 test) |
| Split | 854 train / 183 val / 183 test (stratified, seed 42) | Official MVTec split (normal-only train) |
| Input resolution | $224 \times 224 \times 3$ RGB | $224 \times 224 \times 3$ RGB |
| Backbone | EfficientNetB0 [19] (ImageNet; Stages A–B frozen, Stage C `block7a_*` fine-tuned at $10^{-5}$) | EfficientNetB0 [19] (ImageNet, completely frozen) |
| Environment | Google Colab (`TensorFlow 2.20.0`, `scikit-learn`) | Google Colab (`TensorFlow`, `StandardScaler`, `PCA`, `LedoitWolf`) |
| Key metrics | Test accuracy, per-class & macro P/R/F1, weighted F1 | ROC-AUC, PR-AUC; accuracy, precision, recall, F1, specificity, balanced accuracy at 3 thresholds |

**Standard Metric Definitions:** $\text{Accuracy} = (TP+TN)/(TP+TN+FP+FN)$, $\text{Precision} = TP/(TP+FP)$, $\text{Recall} = TP/(TP+FN)$, $F_1 = 2 \cdot \text{Precision}\cdot\text{Recall}/(\text{Precision}+\text{Recall})$, $\text{Balanced Accuracy} = \tfrac{1}{2}(\text{TPR} + \text{TNR})$.

---

## Experimental Validation and Explainable AI

### Evaluation Protocol for the Next Version (Paper Section VI + Faculty Design)

> **Status: Planned Experiment — NOT Yet Executed.** No cross-validation or leave-one-dataset-out results exist in the paper or notebook.

Paper Section VI specifies the formal next-version protocol:
1. **Stratified 5-fold cross-validation** of the screen classifier on MSD [2] (note: the faculty mentor also suggested exploring a 3-fold / 2-train-1-test cross-dataset design—discussed below).
2. **Grad-CAM localisation evaluation** quantitatively against MSD's pixel-level ground-truth masks (pointing game / IoU), auditing faithfulness [21] across all four classes including misclassifications.
3. **Per-category MVTec AD references** reporting both **image-level and pixel-level ROC-AUC** (removing multi-category pooling).
4. **Leave-one-dataset-out (LODO) anomaly test** over **MVTec AD [8], VisA [9], and BTAD [10]**, in which the threshold rule is selected on **two datasets** and applied **unchanged** to the third held-out dataset (eliminating test-threshold leakage [25]).
5. **Decision-layer calibration** using engineer-labelled verdicts collected via the human-in-the-loop feedback mechanism [23].

### Dataset Compatibility Notes for Screen Cross-Dataset CV (Faculty Requirement)
- **MSD [2] and MVTec AD [8] are incompatible** for joint training or cross-dataset CV because they represent distinct visual domains and label spaces (4 screen-defect classes vs. 15 industrial object/texture categories with binary anomaly labels).
- A valid **screen-defect** 2-train / 1-test setup requires aligned smartphone screen datasets such as **MSD [2]**, **SSGD [6]** (7 defect types; requires semantic label mapping), and an independent real-world smartphone inspection dataset held out strictly for testing.
- **Leakage prevention:** Perceptual-hash audits already detected near-duplicate pairs in MSD (289 pairs across 2,420 files including masks) and MVTec AD (563 pairs across 6,612 files); near-duplicates must be grouped before fold splitting [25].
- **Minority-class constraint:** MSD contains only 20 `good` images (~4 per 5-fold validation fold, ~6–7 per 3-fold fold); collecting additional verified `good` images is required for stable minority-class CV estimates.

---

## Results and Comparison with Existing Research

### 1. Screen-Classification Results (Paper Table II; MSD Test Set, $n = 183$; 3 `good`)

| Stage | Notebook Cells | Acc. (%) | Macro P | Macro R | Macro F1 | Wtd F1 | `good` F1 | `oil` F1 | `scratch` F1 | `stain` F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: frozen** | 142, 155–156 | 91.26 | 0.786 | 0.933 | 0.812 | 0.921 | 0.462 | 0.932 | 0.967 | 0.885 |
| **B: re-weighted** | 196, 198, 200 | 93.99 | 0.796 | 0.796 | 0.796 | 0.940 | 0.333 | 0.942 | 0.975 | 0.933 |
| **C: fine-tuned** | **206–217** | **94.54** | **0.783** | **0.800** | **0.790** | **0.947** | **0.286** | **0.958** | **0.967** | **0.950** |

*Best validation accuracy:* **96.18%** (`0.96175`), reached in both Stage B and Stage C. Per-class Stage C details: `good` (P 0.250, R 0.333, F1 0.286, support 3), `oil` (P 0.966, R 0.950, F1 0.958, support 60), `scratch` (P 0.967, R 0.967, F1 0.967, support 60), `stain` (P 0.950, R 0.950, F1 0.950, support 60).

![Fine-tuned Mobile Screen Confusion Matrix](evidence/classification/confusion_matrix_finetuned_paper.png)
*Re-rendered from exact Stage C counts verified in `new_ml (4).ipynb` cell 217 (`[[1,1,0,1], [2,57,0,1], [1,0,58,1], [0,1,2,57]]`; 173 / 183 = 94.54%).*

### 2. Pooled Hardware Model on MVTec AD (Paper Table III; $n = 1,725$: 467 Normal, 1,258 Anomalous)

Threshold-free ranking metrics: **ROC-AUC = 0.681** (`0.6807`), **PR-AUC = 0.867** (`0.8666`; anomaly prevalence `0.729`). On training normal images, **1.02%** exceeded the 99th-percentile threshold (`369.2`), as intended.

| Threshold $\theta$ | Value | Acc. (%) | Prec. | Rec. | F1 | Spec. | Bal. acc. | Selection note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1: 99th pct. of training** | 369.2 | 43.0 | 0.989 | 0.221 | 0.361 | 0.994 | 0.607 | Normal training data only (`TN=464, FP=3, FN=980, TP=278`) |
| **2: best F1, coarse** | 243.8 | 51.2 | 0.902 | 0.371 | 0.526 | – | 0.631 | 70th pct. test scores (**optimistic** [25]) |
| **3: best F1, fine (deployed)** | **194.5** | **54.4** | **0.842** | **0.462** | **0.597** | – | **0.614** | 60th pct. test scores (**optimistic** [25]; `TN=358, FP=109, FN=677, TP=581`) |

![MVTec AD Confusion Matrix](evidence/anomaly_detection/mvtec_confusion_matrix_paper.png)
*Re-rendered from exact counts at Threshold 3 ($\theta = 194.47$) verified in `new_ml (4).ipynb` cell 286.*

### 3. Technical Interpretation of Current Results

1. **High overall accuracy vs. `good`-class instability:** Accuracy rose from 91.26% to 94.54% (weighted F1 0.921 → 0.947), driven by the three 60-sample defect classes (`oil`, `scratch`, `stain`, all F1 ≥ 0.950). Meanwhile macro-F1 moved from **0.812 → 0.790** because Stage A predicted `good` liberally (`R = 1.000`, `P = 0.300`) whereas Stage C predicted `good` only four times (once correctly; `F1 = 0.286`). With only 3 `good` test images, a single image shifts recall by 33 points—which is why the decision layer flags **every** `good` prediction for review.
2. **High precision vs. low recall in anomaly detection:** At $\theta = 194.5$, **84.2%** of flagged images are anomalous, yet **53.8% (677 / 1,258)** of anomalies are missed. No threshold can overcome a ROC-AUC of **0.681**.
3. **Why pooled ROC-AUC is limited (0.681):** Fitting **one** Gaussian across all 15 MVTec categories mixes bottles, cables, carpets, and screws, so inter-category variance dominates defect deviation. Rippel et al. [12] use the same method family (EfficientNet features, multivariate Gaussian, Mahalanobis distance) **per category** and reach **95.8%**.
4. **PR-AUC prevalence & threshold optimism:** PR-AUC `0.867` reflects a 72.9% positive prevalence baseline; Thresholds 2 and 3 were chosen on test scores [25] and must be replaced by validation/LODO calibration.

### 4. Published Research Comparisons (Paper Table IV — Non-Equivalent Protocols)

> **Scientific Caveat:** Published methods fit **one model per category** (averaged over 15 categories). Our paper result fits **one pooled Gaussian** across all 15 categories. Values are shown for context, **not** as an apples-to-apples ranking.

| Method | Principle | Protocol | Image-level ROC-AUC (%) | Independently reproduced here? |
|---|---|---|---:|---|
| SPADE [14] | $k$-NN on pre-trained features | Per-category (15 models) | 85.5 | **No** |
| PaDiM [13] | Gaussian per patch position | Per-category (15 models) | 95.3 | **No** (Planned) |
| Gaussian AD [12] | Gaussian, EfficientNet-B4 | Per-category (15 models) | 95.8 | **No** |
| CutPaste [16] | Self-supervised augmentation | Per-category (15 models) | 95.2 | **No** |
| DRÆM [17] | Reconstruction + segmentation | Per-category (15 models) | 98.0 | **No** |
| PatchCore [15] | Patch memory bank | Per-category (15 models) | 99.1 | **No** (Planned) |
| **Ours (EfficientNetB0, PCA 121)** | **One Gaussian, all categories (Ledoit–Wolf)** | **Single pooled reference** | **68.1** | **Yes (reported)** |

*Screen-defect comparison note:* Published MSD papers address segmentation [2] or detection [3] and report pixel- or box-level metrics, so they cannot be compared numerically with image-level 4-class classification. Their comparison is strictly one of scope (Table I).

---

## Experimental Comparison and Ablation Studies

### Executed Internal Comparisons (Verified in `new_ml (4).ipynb`)

1. **Screen-classification 3-stage progression** (Table II above; cells 142–217): Stage A (frozen, balanced weights) vs. Stage B (frozen, re-weighted) vs. Stage C (fine-tuned `block7a_*` at $10^{-5}$).
2. **MVTec AD 3-threshold trade-off** (Table III above; cells 273–286): Threshold 1 (`369.2`, train 99th pct.) vs. Threshold 2 (`243.8`, coarse test F1) vs. Threshold 3 (`194.5`, fine test F1).

![MVTec AD Threshold Trade-Off](evidence/anomaly_detection/mvtec_threshold_ablation.png)
*Plotted from executed outputs in `new_ml (4).ipynb` cells 281 and 286 (Thresholds 1 and 3; Threshold 2 `243.8` from cell 283 is recorded in Table III above).*

### Planned Baselines and Ablations (Not Yet Executed)

| Study Category | Experiment | Status | Purpose / Metrics |
|---|---|---|---|
| Screen validation | Stratified 5-fold CV on MSD [2] | `Planned Experiment` | Reduce single-split variance (paper Section VI) |
| XAI evaluation | Grad-CAM localisation vs. MSD pixel masks & sanity checks [21] | `Planned Experiment` | IoU / pointing-game overlap & faithfulness |
| Hardware reference | Per-category PCA–Mahalanobis (script ready in STEP 402) | `Future Evaluation` | Image- and pixel-level ROC-AUC per category |
| Cross-dataset transfer | Leave-one-dataset-out over MVTec AD [8], VisA [9], BTAD [10] | `Planned Experiment` | Threshold chosen on 2 datasets, tested unchanged on 3rd |
| Anomaly baseline | Mahalanobis **without** PCA (1280-D Ledoit–Wolf [18]) | `Planned Experiment` | Isolate PCA contribution vs. shrinkage alone |
| External AD baselines | PaDiM [13], PatchCore [15], Rippel Gaussian AD [12] | `Planned Experiment` | Fair per-category comparison on identical splits |
| Classification baselines | Alternative CNN/segmentation backbones (e.g., FDSNeT [2]) | `Planned Experiment` | Compare area-estimator quality & latency |
| Decision calibration | Empirical scoring using engineer feedback verdicts [23] | `Future Evaluation` | Calibrate $w_s, w_h$, bands, and cost limit |

---

## Implementation Evidence

All visual assets are curated under [`evidence/`](evidence/) with provenance tracked in [`evidence/architecture/README.md`](evidence/architecture/README.md) and machine-readable metrics in [`evidence/evaluation/metrics_summary.json`](evidence/evaluation/metrics_summary.json).

### Training Curves (Genuine Notebook Output)

![Phase 1 Training and Validation Curves](evidence/training/phase1_training_curves.png)
*Genuine notebook output (`paper_figures/training_curves.png`, cells 146–147): Stage A Phase 1 training and validation accuracy/loss over 8 epochs.*

### Stage A Confusion Matrix (Distinguished from Stage C Fine-Tuned Result)

![Phase 1 Notebook Confusion Matrix](evidence/classification/confusion_matrix_phase1_nb.png)
*Genuine notebook output (`paper_figures/confusion_matrix.png`, cell 157): **Stage A (frozen, 91.26%, 167/183)** — preserved separately so it is not confused with **Stage C (fine-tuned, 94.54%, 173/183)** shown in Table II and `evidence/classification/confusion_matrix_finetuned_paper.png`.*

### Verified Paper Figure & Table Traceability

| Paper Item (`IEEE_Explainable_Refurbishment_Decision.pdf`) | Content | Local Evidence Asset | Provenance |
|---|---|---|---|
| Fig. 1 | Dual-branch system architecture | Mermaid diagram above + archived thumbnails | Recreated from paper Fig. 1 & code |
| Fig. 2 | Decision-layer comparison vs. original notebook rules | `backend/tests/test_decision.py` + `fusion.py` | Decision-rule logic implemented & tested (no standalone PNG exported) |
| Table I | Scope of representative work | Literature table above | Aligned with paper Table I |
| Table II | MSD 3-stage screen classifier results | `evidence/classification/confusion_matrix_finetuned_paper.png` (Stage C) + `confusion_matrix_phase1_nb.png` (Stage A) | Verified against `new_ml (4).ipynb` cells 156, 200, 216–217 |
| Table III | Pooled MVTec 3-threshold results | `evidence/anomaly_detection/mvtec_confusion_matrix_paper.png` + `mvtec_threshold_ablation.png` | Verified against cells 281, 283, 286 |
| Table IV | Published MVTec AD ROC-AUC comparison | Context table above | Aligned with paper Table IV |

### Verified Software Test Output

Executed via `backend/.venv/bin/python -m pytest -q`:

```text
.......................                                                  [100%]
23 passed, 1 skipped in 12.21s
```

- **23 passed:** Decision layer, continuous severity Eqs. (3)–(4), fusion Eq. (5), override rules, cost guard, and FastAPI REST API (`test_decision.py`, `test_api.py`).
- **1 skipped:** `test_live_engine.py` (requires TensorFlow and externally stored `.keras` / `.npz` / `.pkl` weights).

---

## Installation

### Python Compatibility
- **Demo mode (API + React UI + decision-layer tests):** Python 3.10+ (verified locally on Python `3.14.3` via `backend/.venv`).
- **Live ML inference (TensorFlow):** Requires **Python 3.10–3.12** (`backend/requirements-ml.txt`: `tensorflow>=2.16,<2.21`).

### Local Setup — Demo Mode & Unit Tests (macOS / Linux)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Local Setup — Live Inference (Optional, Python 3.10–3.12 & External Models)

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

1. **Run unit tests (`23 passed, 1 skipped`):**
   ```bash
   cd backend
   .venv/bin/python -m pytest -q
   ```

2. **Start the local web console (demo mode when `models/` lacks weights):**
   ```bash
   cd backend
   .venv/bin/uvicorn app.main:app --port 8010
   ```
   Open `http://localhost:8010` (API docs at `http://localhost:8010/docs`). Demo-mode outputs are explicitly flagged as **simulated**.

3. **Run live inference on Google Colab:**
   - Upload `refurb_ai_app.zip` to `MyDrive/` and place trained models under `MyDrive/smartphone_refurbishment_ai/models/`.
   - Open [`run_in_colab.ipynb`](run_in_colab.ipynb) and run cells sequentially.

4. **Point local server to downloaded model artifacts (Python 3.10–3.12 + `requirements-ml.txt`):**
   ```bash
   export ARTIFACTS_DIR="/path/to/smartphone_refurbishment_ai/models"
   cd backend
   .venv312/bin/uvicorn app.main:app --port 8010
   ```

### Dataset Preparation & Limitations
- Training, PCA fitting, Mahalanobis scoring, Grad-CAM generation, and MVTec localisation live inside [`new_ml (4).ipynb`](new_ml%20%284%29.ipynb) (Google Colab with KaggleHub downloads for `girish17019/mobile-phone-defect-segmentation-dataset` and `ipythonx/mvtec-ad`).
- Standalone `train.py` / `evaluate.py` / `gradcam.py` CLI scripts are not yet extracted from the notebook.

---

## Repository Structure

```text
anomaly detector/
├── README.md                                  # This research documentation (synced with IEEE paper)
├── Unified_Anomaly_Detection_Project_Summary.pdf
├── new_ml (4).ipynb                           # Main training, XAI, MVTec & STEP 400-403 export notebook
├── new_ml (4).backup.ipynb                    # Backup snapshot of training notebook
├── run_in_colab.ipynb                         # Google Colab launcher for the web console
├── export_research_figures.py                 # Helper script for extracting notebook figures
├── refurb_ai_app.zip                          # Packaged app archive for Colab deployment
├── backend/
│   ├── app/
│   │   ├── config.py                          # Env config & editable default Eqs. (3)–(5) parameters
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
├── paper_figures/                             # Extracted notebook figures (Stage A CM, curves, Grad-CAM)
├── research_figures_selected/                 # Selected raw notebook figure exports
└── evidence/                                  # Curated, provenance-tagged research evidence
    ├── architecture/README.md                 # Complete asset provenance table
    ├── classification/                        # Stage C CM (re-rendered), Stage A CM, MSD samples/masks
    ├── anomaly_detection/                     # MVTec CM, threshold ablation, localisation heat maps
    ├── explainability/                        # Grad-CAM overlay, bounding box, binary mask
    ├── training/                              # Stage A Phase 1 accuracy & loss curves
    └── evaluation/metrics_summary.json        # Machine-readable verified metrics record
```

---

## Limitations

1. **Severe class imbalance in MSD:** Only 20 `good` images total (3 in test); one image shifts recall by 33 points (`F1 = 0.286` in Stage C).
2. **Proxy hardware dataset:** MVTec AD contains industrial objects and textures, not internal smartphone hardware.
3. **Pooled normality reference:** Fitting one Gaussian across all 15 MVTec categories limits ROC-AUC to **0.681** (vs. 95.8% per-category [12]).
4. **Optimistic test-selected thresholds:** Thresholds 2 (`243.8`) and 3 (`194.5`) in Table III were chosen on test scores [25]; Threshold 1 (`369.2`) from normal data alone achieves only `0.221` recall.
5. **No decision-level ground truth:** Fusion weights, bands, and cost schedules were set by expert judgement; no ground-truth dataset of refurbishment decisions exists to score the decision layer.
6. **Coarse Grad-CAM resolution:** `top_conv` is $7 \times 7$, so area estimates $a_s$ are approximate and saliency faithfulness should be tested [21].
7. **Missing executed baselines & CV:** Stratified 5-fold CV, per-category MVTec evaluation, LODO over MVTec AD / VisA / BTAD, and external AD baseline runs remain planned.
8. **Near-duplicate pairs:** Perceptual-hash auditing detected near-duplicates in MSD (289 pairs including masks) and MVTec AD (563 pairs); future CV splits must group duplicates to avoid leakage [25].
9. **Notebook split history:** An earlier split cell printed `853/184/183`, whereas the loaded CSV split used for reported training is `854/183/183`.

---

## Future Work

1. **Execute next-version protocol (paper Section VI):** Stratified 5-fold CV on MSD [2], Grad-CAM localisation vs. MSD pixel masks, per-category MVTec references (image- and pixel-level ROC-AUC), and leave-one-dataset-out evaluation across MVTec AD [8], VisA [9], and BTAD [10].
2. **Balanced real-device data:** Collect more verified `good` screen images and real internal smartphone hardware datasets across manufacturers and lighting.
3. **Calibrate decision layer:** Use engineer feedback verdicts [23] and actual repair costs/resale values to calibrate Eqs. (3)–(5) weights, bands, and cost limit.
4. **Plug-in stronger detectors:** Evaluate replacing Grad-CAM area estimation with FDSNeT [2] or pooled Mahalanobis with PatchCore [15] without modifying the decision rules.
5. **Reproducible CLI & edge deployment:** Extract standalone training/evaluation scripts, pin package versions, and benchmark quantisation / ONNX / TFLite latency.

---

## Research References

Exact **25 references [1]–[25]** matching `IEEE_Explainable_Refurbishment_Decision.pdf` verbatim (numbering, authors, titles, venues, pages, and DOIs).

1. R. Mohandas, M. Southern, C. Fitzpatrick, and M. Hayes, “Deep learning enabled computer vision in remanufacturing and refurbishment applications: Defect detection and grading for smart phones,” *J. Remanufacturing*, vol. 15, no. 1, pp. 65–95, 2025, doi: https://doi.org/10.1007/s13243-024-00147-2.
2. J. Zhang, R. Ding, M. Ban, and T. Guo, “FDSNeT: An accurate real-time surface defect segmentation network,” in *Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)*, 2022, pp. 3803–3807, doi: https://doi.org/10.1109/ICASSP43922.2022.9747311.
3. İ. Akgül, “A novel deep learning method for detecting defects in mobile phone screen surface based on machine vision,” *Sakarya Univ. J. Sci.*, vol. 27, no. 2, pp. 442–451, 2023, doi: https://doi.org/10.16984/saufenbilder.1221346.
4. A. Liang, Q. Wang, and X. Wu, “Context-enhanced network with spatial-aware graph for smartphone screen defect detection,” *Sensors*, vol. 24, no. 11, Art. no. 3430, 2024, doi: https://doi.org/10.3390/s24113430.
5. Z. Cao, K. Liang, S. Tang, and C. Zhang, “Applications of the FusionScratchNet algorithm based on convolutional neural networks and transformer models in the detection of cell phone screen scratches,” *Electronics*, vol. 14, no. 1, Art. no. 134, 2025, doi: https://doi.org/10.3390/electronics14010134.
6. H. Han, R. Yang, S. Li, R. Hu, and X. Li, “SSGD: A smartphone screen glass dataset for defect detection,” in *Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)*, 2023, pp. 1–5, doi: https://doi.org/10.1109/ICASSP49357.2023.10096682.
7. P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, “MVTec AD—A comprehensive real-world dataset for unsupervised anomaly detection,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 9584–9592, doi: https://doi.org/10.1109/CVPR.2019.00982.
8. P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, “The MVTec anomaly detection dataset: A comprehensive real-world dataset for unsupervised anomaly detection,” *Int. J. Comput. Vis.*, vol. 129, no. 4, pp. 1038–1059, 2021, doi: https://doi.org/10.1007/s11263-020-01400-4.
9. Y. Zou, J. Jeong, L. Pemula, D. Zhang, and O. Dabeer, “SPot-the-difference self-supervised pre-training for anomaly detection and segmentation,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, LNCS vol. 13690, 2022, pp. 392–408, doi: https://doi.org/10.1007/978-3-031-20056-4_23.
10. P. Mishra, R. Verk, D. Fornasier, C. Piciarelli, and G. L. Foresti, “VT-ADL: A vision transformer network for image anomaly detection and localization,” in *Proc. IEEE 30th Int. Symp. Ind. Electron. (ISIE)*, 2021, pp. 1–6, doi: https://doi.org/10.1109/ISIE45552.2021.9576231.
11. J. Liu, G. Xie, J. Wang, S. Li, C. Wang, F. Zheng, and Y. Jin, “Deep industrial image anomaly detection: A survey,” *Mach. Intell. Res.*, vol. 21, no. 1, pp. 104–135, 2024, doi: https://doi.org/10.1007/s11633-023-1459-z.
12. O. Rippel, P. Mertens, and D. Merhof, “Modeling the distribution of normal data in pre-trained deep features for anomaly detection,” in *Proc. 25th Int. Conf. Pattern Recognit. (ICPR)*, 2021, pp. 6726–6733, doi: https://doi.org/10.1109/ICPR48806.2021.9412109.
13. T. Defard, A. Setkov, A. Loesch, and R. Audigier, “PaDiM: A patch distribution modeling framework for anomaly detection and localization,” in *Proc. ICPR Int. Workshops Challenges*, LNCS vol. 12664, 2021, pp. 475–489, doi: https://doi.org/10.1007/978-3-030-68799-1_35.
14. N. Cohen and Y. Hoshen, “Sub-image anomaly detection with deep pyramid correspondences,” 2020, arXiv:2005.02357, doi: https://doi.org/10.48550/arXiv.2005.02357. *(Preprint)*
15. K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, “Towards total recall in industrial anomaly detection,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 14298–14308, doi: https://doi.org/10.1109/CVPR52688.2022.01392.
16. C.-L. Li, K. Sohn, J. Yoon, and T. Pfister, “CutPaste: Self-supervised learning for anomaly detection and localization,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 9659–9669, doi: https://doi.org/10.1109/CVPR46437.2021.00954.
17. V. Zavrtanik, M. Kristan, and D. Skočaj, “DRÆM—A discriminatively trained reconstruction embedding for surface anomaly detection,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 8310–8319, doi: https://doi.org/10.1109/ICCV48922.2021.00822.
18. O. Ledoit and M. Wolf, “A well-conditioned estimator for large-dimensional covariance matrices,” *J. Multivariate Anal.*, vol. 88, no. 2, pp. 365–411, 2004, doi: https://doi.org/10.1016/S0047-259X(03)00096-4.
19. M. Tan and Q. V. Le, “EfficientNet: Rethinking model scaling for convolutional neural networks,” in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 97, 2019, pp. 6105–6114, doi: https://doi.org/10.48550/arXiv.1905.11946.
20. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” *Int. J. Comput. Vis.*, vol. 128, no. 2, pp. 336–359, 2020, doi: https://doi.org/10.1007/s11263-019-01228-7.
21. J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, 2018, pp. 9505–9515, doi: https://doi.org/10.48550/arXiv.1810.03292.
22. A. Barredo Arrieta et al., “Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI,” *Inf. Fusion*, vol. 58, pp. 82–115, 2020, doi: https://doi.org/10.1016/j.inffus.2019.12.012.
23. E. Mosqueira-Rey, E. Hernández-Pereira, D. Alonso-Ríos, J. Bobes-Bascarán, and Á. Fernández-Leal, “Human-in-the-loop machine learning: A state of the art,” *Artif. Intell. Rev.*, vol. 56, no. 4, pp. 3005–3054, 2023, doi: https://doi.org/10.1007/s10462-022-10246-w.
24. Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie, “Class-balanced loss based on effective number of samples,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 9260–9269, doi: https://doi.org/10.1109/CVPR.2019.00949.
25. S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: https://doi.org/10.1016/j.patter.2023.100804.

---

## Citation Information

```bibtex
@misc{soli_refurb_decision_2026,
  title  = {Explainable Decision-Level Fusion of Screen-Defect Classification and
            Hardware Anomaly Detection for Cost-Aware Smartphone Refurbishment},
  author = {Soli, Dhana Sri and Sreenidhi, Pagidimarri and Tirumalareddy, Prathima
            and Kamala Kumari, S.},
  note   = {Manuscript PDF: IEEE\_Explainable\_Refurbishment\_Decision.pdf},
  year   = {2026}
}
```

---

## License and Acknowledgements

- **License:** No `LICENSE` file has been selected yet. Choose an open-source license (e.g., MIT or Apache-2.0) prior to formal release. Third-party datasets (MSD [2], MVTec AD [7], [8]) remain governed by their upstream licenses.
- **Acknowledgements:** We acknowledge the maintainers of **MVTec AD** [7], [8], **MSD** [2], TensorFlow/Keras, scikit-learn, and the open-source computer vision community.

---

## Faculty Requirement Audit Checklist

| Faculty requirement | README section | Evidence available | Status |
|---|---|---|---|
| Difference from existing work | [Research Gap and Difference from Existing Work](#research-gap-and-difference-from-existing-work) | Paper Table I + extended 12-row verified comparison (`[1]–[17]`, `[20]–[22]`) | **Complete** |
| Cross-dataset / CV experiment | [Experimental Validation and Explainable AI](#experimental-validation-and-explainable-ai) | Paper Section VI protocol (5-fold CV, LODO over MVTec/VisA/BTAD) + duplicate audit (**not yet executed**) | **Planned (Protocol Documented)** |
| Explainable AI | [Explainable AI and Grad-CAM](#explainable-ai-and-grad-cam) | 3-level explanations, Eq. (1), genuine `scratch` Grad-CAM + mask/bbox + $q_{99}$-calibrated map $D$ + faithfulness note [21] | **Partially Complete** (multi-class mask eval planned) |
| AI content improvement | Entire README | Technical IEEE-style prose aligned with `IEEE_Explainable_Refurbishment_Decision.pdf` | **Complete** |
| 20–25 references | [Research References](#research-references) | **Exact 25 references [1]–[25]** synced verbatim with authoritative paper | **Complete** |
| Experimental distinction | [Experimental Comparison and Ablation Studies](#experimental-comparison-and-ablation-studies) | Table II 3-stage progression + Table III 3-threshold sweep + planned ablations | **Partially Complete** (external baselines pending) |
| Result comparison | [Results and Comparison with Existing Research](#results-and-comparison-with-existing-research) | Paper Tables II–IV with per-category vs. pooled caveat & threshold optimism [25] | **Complete (Contextualized)** |
| Research novelty | [Research Novelty and Contributions](#research-novelty-and-contributions) | Decision-layer novelty, 5-fault audit, 3-level explanations, honest limits | **Complete** |
| Implementation proof | [Implementation Evidence](#implementation-evidence) & [Execution and Reproducibility](#execution-and-reproducibility) | Curated `evidence/`, `metrics_summary.json`, `new_ml (4).ipynb`, `backend/` + `frontend/`, `23 passed, 1 skipped` pytest | **Complete (Local Artifacts)** |
