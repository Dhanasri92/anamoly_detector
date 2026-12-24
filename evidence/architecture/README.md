# Evidence Directory — Asset Provenance Index

This directory organizes genuine project artifacts and explicitly labeled summary plots referenced by the top-level [README.md](../../README.md).

## Provenance Legend

- **Genuine Notebook Output**: Exported directly and unmodified from executed cells in [`new_ml (4).ipynb`](../../new_ml%20%284%29.ipynb).
- **Re-rendered from Recorded Counts**: Generated programmatically via `matplotlib` solely from exact numerical counts reported in `IEEE_Explainable_Refurbishment_Decision.pdf` and verified notebook cell outputs (explicitly labeled in each figure subtitle).

## Inventory

| File | Provenance | Source | Notes |
|---|---|---|---|
| `classification/confusion_matrix_finetuned_paper.png` | Re-rendered from recorded counts | Paper Table II (Stage C); notebook cell 217 | Fine-tuned model (`173 / 183 = 94.54%`, Macro F1 `0.7901`) |
| `classification/confusion_matrix_phase1_nb.png` | Genuine notebook output | `paper_figures/confusion_matrix.png` (cell 157) | **Stage A (frozen, `167 / 183 = 91.26%`)**, *not* Stage C (`94.54%`) |
| `classification/mobile_dataset_samples.png` | Genuine notebook output | Notebook cell 127 | Sample images from the 4-class MSD screen dataset |
| `classification/mobile_augmented_samples.png` | Genuine notebook output | Notebook cell 134 | Augmented training samples |
| `classification/mobile_defect_masks.png` | Genuine notebook output | Notebook cell 26 | Reference defect masks accompanying MSD samples |
| `anomaly_detection/mvtec_confusion_matrix_paper.png` | Re-rendered from recorded counts | Paper Table III (Threshold 3); notebook cell 286 | Pooled PCA–Mahalanobis at `θ = 194.47` (`TN=358, FP=109, FN=677, TP=581`) |
| `anomaly_detection/mvtec_threshold_ablation.png` | Re-rendered from recorded counts | Notebook cells 281 and 286 | Comparison of Threshold 1 (`369.21`) vs. Threshold 3 (`194.47`); Threshold 2 (`243.83`) in Table III |
| `anomaly_detection/mvtec_localization_heatmap.png` | Genuine notebook output | Notebook cell 295 | Spatial Mahalanobis anomaly heatmap (paper Fig. 1 thumbnail) |
| `anomaly_detection/mvtec_localization_postprocessed.png` | Genuine notebook output | Notebook cell 347 | Post-processed MVTec localization overlay |
| `anomaly_detection/mvtec_sample_bottle_good.png` | Genuine notebook output | Notebook cell 263 | MVTec AD normal sample (`bottle/good`; paper Fig. 1 thumbnail) |
| `anomaly_detection/mvtec_dataset_samples.png` | Genuine notebook output | Notebook cell 27 | Multi-category MVTec AD samples |
| `explainability/gradcam_scratch_sample.png` | Genuine notebook output | Notebook cell 230 / `paper_figures/gradcam.png` | Grad-CAM overlay for `scratch` (paper Fig. 1 thumbnail; `100.00%` softmax confidence) |
| `explainability/gradcam_bbox_localization.png` | Genuine notebook output | Notebook cell 238 | Approximate bounding-box extraction from thresholded Grad-CAM (`area = 28.63%`, `14,365 / 50,176` pixels at threshold `0.50`, cells 234–238) |
| `explainability/gradcam_defect_mask.png` | Genuine notebook output | Notebook cell 239 | Binary mask derived from thresholded Grad-CAM activation |
| `training/phase1_training_curves.png` | Genuine notebook output | `paper_figures/training_curves.png` (cells 146–147) | Stage A Phase 1 accuracy & loss curves over 8 epochs |
| `training/phase1_accuracy_curve.png` | Genuine notebook output | `paper_figures/accuracy.png` (cell 146) | Stage A Phase 1 accuracy curve |
| `training/phase1_loss_curve.png` | Genuine notebook output | `paper_figures/loss.png` (cell 147) | Stage A Phase 1 loss curve |
| `evaluation/metrics_summary.json` | Verified structured record | Paper Tables II–III & notebook cells | Machine-readable provenance of all reported metrics |
