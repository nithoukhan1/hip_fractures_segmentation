# The last round: results against the pass rule fixed in advance (Analysis/30 section 7)

Built by `scripts/last_round_table.py` from the filed runs and `results/analysis/P_last_round_vs_backbone/`. Out of fold = 1,043 femurs, five folds grouped by x-ray, seed 2026; test = the released 210 femurs. Decisions at each run's own out-of-fold Youden threshold.

**How to read:** model tables are ranked by macro-F1, best first; the best value of each column is in **bold**.

## 1. Stage 1, criterion by criterion

| Arm (MaskGeo-Net run) | 1. Macro-F1 >= .850 | 2. Against the original backbone | 3. Over the same-recipe backbone (>= +.010) | 4. Accuracy >= 88.4% and Dice >= .767 | Stage 1 |
|---|---|---|---|---|---|
| Self-supervised pre-training | 0.808 **no** | -0.018, p = 0.276 (Holm 0.276) **no** | -0.019 **no** | 86.7% / 0.767 **no** | **FAILS** |
| Early-learning regularisation | 0.792 **no** | -0.033, p = 0.016 (Holm 0.031) **no** | -0.022 **no** | 86.8% / 0.764 **no** | **FAILS** |

## 2a. Out of fold

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | **0.996** | **0.981** | 0.972 | **88.9%** | **0.838** | **0.854** | **0.825** | **0.684** | 0.777 | 0.792 | 0.657 |
| 2 | Backbone + self-supervised pre-training | 0.995 | 0.978 | 0.983 | 88.1% | 0.827 | 0.844 | 0.814 | 0.596 | **0.779** | 0.796 | **0.660** |
| 3 | ConvNeXt U-Net (backbone), seed 2026 | 0.995 | 0.972 | **0.992** | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | 0.777 | **0.799** | 0.658 |
| 4 | Backbone + early-learning regularisation | 0.992 | **0.981** | 0.986 | 87.3% | 0.814 | 0.834 | 0.802 | 0.614 | 0.775 | 0.790 | 0.656 |
| 5 | MaskGeo-Net + self-supervised pre-training | 0.994 | 0.974 | 0.978 | 86.7% | 0.808 | 0.824 | 0.794 | 0.561 | 0.767 | 0.788 | 0.646 |
| 6 | MaskGeo-Net + early-learning regularisation | 0.993 | 0.974 | 0.981 | 86.8% | 0.792 | 0.825 | 0.775 | 0.491 | 0.764 | 0.785 | 0.643 |

## 2b. Test, one model per fold (mean of five)

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Backbone + early-learning regularisation | 0.997 | 0.981 | 0.988 | 86.2% | **0.788** | 0.824 | **0.771** | 0.388 | 0.725 | 0.739 | 0.593 |
| 2 | MaskGeo-Net (proposed), seed 2026 | 0.998 | 0.982 | 0.969 | **86.5%** | 0.782 | **0.827** | 0.761 | 0.312 | 0.729 | 0.742 | 0.596 |
| 3 | MaskGeo-Net + early-learning regularisation | 0.994 | 0.963 | 0.985 | 85.7% | 0.778 | 0.817 | 0.752 | 0.325 | 0.714 | 0.742 | 0.584 |
| 4 | Backbone + self-supervised pre-training | **0.999** | **0.986** | 0.988 | 85.5% | 0.776 | 0.815 | 0.756 | **0.400** | 0.730 | 0.740 | 0.597 |
| 5 | ConvNeXt U-Net (backbone), seed 2026 | **0.999** | 0.983 | **1.000** | 86.0% | 0.776 | 0.821 | 0.757 | 0.312 | **0.734** | **0.746** | **0.600** |
| 6 | MaskGeo-Net + self-supervised pre-training | 0.997 | 0.977 | 0.969 | 85.5% | 0.773 | 0.815 | 0.753 | 0.325 | 0.726 | 0.743 | 0.593 |

## 2c. Test, five-model ensemble

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Backbone + early-learning regularisation | **1.000** | **1.000** | 0.985 | **86.7%** | **0.797** | **0.830** | **0.777** | **0.500** | 0.732 | 0.732 | 0.600 |
| 2 | MaskGeo-Net (proposed), seed 2026 | 0.999 | 0.993 | 0.908 | 85.7% | 0.786 | 0.818 | 0.767 | 0.312 | 0.734 | 0.739 | 0.603 |
| 3 | MaskGeo-Net + self-supervised pre-training | 0.999 | 0.986 | 0.969 | 86.2% | 0.785 | 0.823 | 0.760 | 0.375 | 0.735 | 0.745 | 0.603 |
| 4 | ConvNeXt U-Net (backbone), seed 2026 | 0.999 | 0.993 | **1.000** | **86.7%** | 0.779 | 0.829 | 0.757 | 0.312 | **0.744** | 0.749 | **0.611** |
| 5 | MaskGeo-Net + early-learning regularisation | 0.998 | 0.931 | **1.000** | 85.7% | 0.766 | 0.816 | 0.739 | 0.250 | 0.706 | **0.758** | 0.582 |
| 6 | Backbone + self-supervised pre-training | **1.000** | **1.000** | 0.954 | 84.3% | 0.762 | 0.800 | 0.748 | 0.375 | 0.738 | 0.738 | 0.605 |

## 3. What each recipe did to each model (out of fold, same model without the recipe = 0)

| Recipe | Model | Macro-F1 | Accuracy | Dice (all fractures) |
|---|---|---|---|---|
| Self-supervised pre-training | MaskGeo-Net (proposed) | -0.030 (p = 0.052) | -2.2 points (p = 0.009) | -0.010 (p = 0.000) |
| Self-supervised pre-training | ConvNeXt U-Net (backbone) | +0.001 (p = 0.942) | -0.3 points (p = 0.788) | +0.002 (p = 0.814) |
| Early-learning regularisation | MaskGeo-Net (proposed) | -0.045 (p = 0.002) | -2.1 points (p = 0.006) | -0.013 (p = 0.000) |
| Early-learning regularisation | ConvNeXt U-Net (backbone) | -0.011 (p = 0.402) | -1.1 points (p = 0.193) | -0.001 (p = 0.188) |

