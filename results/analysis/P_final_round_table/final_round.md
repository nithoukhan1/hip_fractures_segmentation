# The final round: results against the pass rule fixed in advance

Built by `scripts/push_round_table.py` from the filed runs and the paired statistics in `results/analysis/P_final_round_vs_backbone/`. Out of fold = 1,043 femurs, five-fold cross-validation grouped by x-ray; test = the released 210 femurs. Decisions at each run's own out-of-fold Youden threshold.

**How to read:** model tables are ranked by macro-F1 (the primary endpoint), best first; the best value of each column is in **bold** (ties too).

## Table 1. Stage 1 of the pass rule (Analysis/28 section 7), seed 2026

A candidate passes only if all four hold: macro-F1 ≥ 0.850; paired randomisation test against the backbone (whole x-rays swapped) p < 0.05; 6-class accuracy ≥ 88.4% (the backbone's); Dice (all fractures) ≥ 0.767. A second round is allowed only if a candidate reaches macro-F1 ≥ .840.

| Candidate | Macro-F1 (95% interval) | ≥ .850? | Difference vs backbone | p < .05? | 6-class accuracy | ≥ 88.4%? | Dice (all fractures) | ≥ .767? | Stage 1 |
|---|---|---|---|---|---|---|---|---|---|
| MaskGeo-Net + DySample upsampling | 0.834 (0.798–0.863) | **no** | +0.008, p = 0.54 | **no** | 89.1% | yes | 0.771 | yes | **fails** |
| MaskGeo-Net + SegFormer encoder (dual encoder) | 0.793 (0.757–0.828) | **no** | -0.032, p = 0.04 | **no** | 87.2% | **no** | 0.767 | yes | **fails** |

## Table 2. Out of fold (1,043 femurs): every standard metric

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | 0.996 | 0.981 | 0.972 | 88.9% | **0.838** | 0.854 | **0.825** | **0.684** | **0.777** | 0.792 | 0.657 |
| 2 | MaskGeo-Net + DySample upsampling | **0.997** | 0.962 | **0.994** | **89.1%** | 0.834 | **0.856** | 0.812 | 0.667 | 0.771 | **0.801** | 0.653 |
| 3 | MaskGeo-Net (proposed), seed 4026 | 0.996 | 0.966 | 0.992 | 88.5% | 0.827 | 0.848 | 0.803 | 0.579 | 0.768 | 0.795 | 0.649 |
| 4 | ConvNeXt U-Net (backbone) | 0.995 | 0.972 | 0.992 | 88.4% | 0.825 | 0.847 | 0.804 | 0.544 | **0.777** | 0.799 | **0.658** |
| 5 | MaskGeo-Net (proposed), seed 3026 | 0.996 | **0.985** | 0.970 | 87.7% | 0.821 | 0.839 | 0.817 | 0.649 | 0.774 | 0.785 | 0.653 |
| 6 | SegFormer-B2, seed 2026 | 0.994 | 0.976 | 0.970 | 87.9% | 0.817 | 0.841 | 0.810 | 0.579 | 0.766 | 0.784 | 0.644 |
| 7 | MaskGeo-Net + SegFormer encoder (dual encoder) | 0.995 | 0.968 | 0.992 | 87.2% | 0.793 | 0.830 | 0.770 | 0.474 | 0.767 | 0.793 | 0.649 |

## Table 3. Released test set, one model (mean of the 5 fold models)

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SegFormer-B2, seed 2026 | 0.997 | 0.986 | 0.982 | 86.8% | **0.797** | 0.831 | **0.777** | **0.412** | 0.725 | 0.735 | 0.590 |
| 2 | MaskGeo-Net (proposed), seed 4026 | 0.998 | 0.961 | 0.991 | **87.0%** | **0.797** | **0.833** | 0.775 | 0.312 | 0.722 | 0.751 | 0.592 |
| 3 | MaskGeo-Net (proposed), seed 3026 | 0.998 | **0.989** | 0.982 | 86.5% | 0.788 | 0.827 | 0.769 | 0.325 | **0.734** | 0.742 | **0.602** |
| 4 | MaskGeo-Net + SegFormer encoder (dual encoder) | **0.999** | 0.974 | 0.994 | 85.9% | 0.786 | 0.819 | 0.762 | 0.325 | 0.725 | 0.744 | 0.593 |
| 5 | MaskGeo-Net + DySample upsampling | 0.997 | 0.961 | 0.994 | 86.5% | 0.783 | 0.826 | 0.759 | 0.325 | 0.725 | **0.754** | 0.595 |
| 6 | MaskGeo-Net (proposed), seed 2026 | 0.998 | 0.982 | 0.969 | 86.5% | 0.782 | 0.827 | 0.761 | 0.312 | 0.729 | 0.742 | 0.596 |
| 7 | ConvNeXt U-Net (backbone) | **0.999** | 0.983 | **1.000** | 86.0% | 0.776 | 0.821 | 0.757 | 0.312 | **0.734** | 0.746 | 0.600 |

## Table 4. Released test set, five-fold ensemble

| Rank | Model | AUC | Sensitivity | Specificity | 6-class accuracy | Macro-F1 | Kappa | Balanced accuracy | Garden I-II recall | Dice (all fractures) | Dice (detected) | IoU (all fractures) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net + SegFormer encoder (dual encoder) | **0.999** | **0.993** | **1.000** | **88.1%** | **0.818** | **0.848** | **0.795** | **0.375** | 0.741 | 0.746 | 0.608 |
| 2 | SegFormer-B2, seed 2026 | **0.999** | 0.986 | **1.000** | **88.1%** | 0.804 | **0.848** | 0.786 | **0.375** | 0.737 | 0.747 | 0.604 |
| 3 | MaskGeo-Net (proposed), seed 4026 | **0.999** | 0.966 | **1.000** | 87.1% | 0.792 | 0.835 | 0.773 | 0.250 | 0.733 | 0.759 | 0.604 |
| 4 | MaskGeo-Net + DySample upsampling | 0.998 | 0.952 | **1.000** | 87.6% | 0.791 | 0.841 | 0.764 | 0.312 | 0.727 | **0.763** | 0.600 |
| 5 | MaskGeo-Net (proposed), seed 2026 | **0.999** | **0.993** | 0.908 | 85.7% | 0.786 | 0.818 | 0.767 | 0.312 | 0.734 | 0.739 | 0.603 |
| 6 | ConvNeXt U-Net (backbone) | **0.999** | **0.993** | **1.000** | 86.7% | 0.779 | 0.829 | 0.757 | 0.312 | **0.744** | 0.749 | **0.611** |
| 7 | MaskGeo-Net (proposed), seed 3026 | **0.999** | **0.993** | 0.923 | 84.8% | 0.774 | 0.806 | 0.757 | 0.312 | 0.742 | 0.747 | **0.611** |

## Table 5. F1 per class, out of fold

| Rank | Model | Macro-F1 | No fracture | Neck Garden I-II | Neck Garden III-IV | Pertroch. Evans I-II | Pertroch. Evans III-V | Subtrochanteric |
|---|---|---|---|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | **0.838** | 0.968 | 0.696 | 0.913 | **0.785** | 0.849 | 0.813 |
| 2 | MaskGeo-Net + DySample upsampling | 0.834 | 0.963 | **0.724** | **0.920** | 0.766 | **0.867** | 0.762 |
| 3 | MaskGeo-Net (proposed), seed 4026 | 0.827 | 0.965 | 0.688 | 0.905 | 0.764 | 0.859 | 0.781 |
| 4 | ConvNeXt U-Net (backbone) | 0.825 | 0.970 | 0.620 | 0.906 | 0.752 | 0.861 | **0.844** |
| 5 | MaskGeo-Net (proposed), seed 3026 | 0.821 | **0.971** | 0.661 | 0.903 | 0.742 | 0.840 | 0.812 |
| 6 | SegFormer-B2, seed 2026 | 0.817 | 0.963 | 0.623 | 0.909 | 0.755 | 0.855 | 0.800 |
| 7 | MaskGeo-Net + SegFormer encoder (dual encoder) | 0.793 | 0.966 | 0.581 | 0.900 | 0.750 | 0.832 | 0.730 |

## Table 6. Oracle test: macro-F1 with the model's own outline and with the true outline (out of fold)

The same trained models; at test time the predicted outline is replaced by the annotated one. The gain is how much each model's grade still depends on outline quality.

| Rank | Model | Own outline | True outline | Gain |
|---|---|---|---|---|
| 1 | MaskGeo-Net (proposed), seed 2026 | **0.838** | **0.845** | +0.008 |
| 2 | MaskGeo-Net + DySample upsampling | 0.834 | 0.822 | -0.012 |
| 3 | MaskGeo-Net (proposed), seed 4026 | 0.827 | 0.837 | +0.010 |
| 4 | MaskGeo-Net (proposed), seed 3026 | 0.821 | 0.834 | +0.013 |
| 5 | MaskGeo-Net + SegFormer encoder (dual encoder) | 0.793 | 0.817 | **+0.024** |

## Table 7. Each candidate minus MaskGeo-Net seed 2026 (same seed, same folds)

Macro-F1: randomisation test (whole x-rays swapped, 95% interval of the difference); p (Holm) adjusts across the 2 candidates. Accuracy: exact McNemar. Dice: Wilcoxon signed-rank on fractured femurs.

| Candidate | Macro-F1 difference, out of fold | p | p (Holm, 2) | 6-class accuracy | Dice (all fractures) | Macro-F1 difference, test ensemble |
|---|---|---|---|---|---|---|
| MaskGeo-Net + DySample upsampling | -0.004 (-0.026 to +0.016) | 0.713 | 0.713 | +0.2 points, p = 0.88 | -0.006, p = 0.75 | +0.005, p = 0.86 |
| MaskGeo-Net + SegFormer encoder (dual encoder) | -0.044 (-0.075 to -0.016) | 0.002 | 0.004 | -1.7 points, p = 0.03 | -0.010, p = 0.04 | +0.032, p = 0.13 |
