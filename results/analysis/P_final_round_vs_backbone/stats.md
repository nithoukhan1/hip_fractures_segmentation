# Statistics: S10_m0_convnext_unet, S09_segformer_b2, A3_geometry, A3D_dysample, A3F_dual_encoder

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## S10_m0_convnext_unet: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.990–0.998 |
| fracture_sensitivity | 0.972 | 0.960–0.984 |
| fracture_specificity | 0.992 | 0.981–1.000 |
| accuracy_6class | 0.884 | 0.864–0.902 |
| macro_f1 | 0.825 | 0.793–0.855 |
| balanced_accuracy | 0.804 | 0.768–0.839 |
| kappa | 0.847 | 0.821–0.870 |
| dice_fractured_mean | 0.777 | 0.764–0.789 |
| dice_detected_mean | 0.799 | 0.790–0.807 |
| garden12_recall | 0.544 | 0.412–0.677 |
| auc_fracture (DeLong) | 0.995 | 0.991–0.998 |
| accuracy_6class (exact) | 922/1043 = 0.884 | 0.863–0.903 |

## S10_m0_convnext_unet: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.820–0.912 |
| macro_f1 | 0.779 | 0.695–0.849 |
| balanced_accuracy | 0.757 | 0.692–0.825 |
| kappa | 0.829 | 0.770–0.886 |
| dice_fractured_mean | 0.744 | 0.718–0.766 |
| dice_detected_mean | 0.749 | 0.725–0.770 |
| garden12_recall | 0.312 | 0.091–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## S09_segformer_b2: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.990–0.997 |
| fracture_sensitivity | 0.976 | 0.965–0.987 |
| fracture_specificity | 0.970 | 0.951–0.986 |
| accuracy_6class | 0.879 | 0.858–0.898 |
| macro_f1 | 0.817 | 0.784–0.847 |
| balanced_accuracy | 0.810 | 0.775–0.844 |
| kappa | 0.841 | 0.814–0.865 |
| dice_fractured_mean | 0.766 | 0.753–0.778 |
| dice_detected_mean | 0.784 | 0.774–0.794 |
| garden12_recall | 0.579 | 0.450–0.714 |
| auc_fracture (DeLong) | 0.994 | 0.990–0.998 |
| accuracy_6class (exact) | 917/1043 = 0.879 | 0.858–0.898 |

## S09_segformer_b2: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.881 | 0.834–0.923 |
| macro_f1 | 0.804 | 0.721–0.870 |
| balanced_accuracy | 0.786 | 0.718–0.854 |
| kappa | 0.848 | 0.790–0.900 |
| dice_fractured_mean | 0.737 | 0.711–0.760 |
| dice_detected_mean | 0.747 | 0.725–0.767 |
| garden12_recall | 0.375 | 0.125–0.625 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 185/210 = 0.881 | 0.829–0.921 |

## A3_geometry: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.992–0.998 |
| fracture_sensitivity | 0.981 | 0.970–0.991 |
| fracture_specificity | 0.972 | 0.953–0.989 |
| accuracy_6class | 0.889 | 0.869–0.907 |
| macro_f1 | 0.838 | 0.805–0.866 |
| balanced_accuracy | 0.825 | 0.789–0.860 |
| kappa | 0.854 | 0.829–0.878 |
| dice_fractured_mean | 0.777 | 0.765–0.788 |
| dice_detected_mean | 0.792 | 0.783–0.801 |
| garden12_recall | 0.684 | 0.561–0.803 |
| auc_fracture (DeLong) | 0.996 | 0.992–0.999 |
| accuracy_6class (exact) | 927/1043 = 0.889 | 0.868–0.907 |

## A3_geometry: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.908 | 0.828–0.970 |
| accuracy_6class | 0.857 | 0.803–0.904 |
| macro_f1 | 0.786 | 0.703–0.854 |
| balanced_accuracy | 0.767 | 0.698–0.833 |
| kappa | 0.818 | 0.750–0.876 |
| dice_fractured_mean | 0.734 | 0.706–0.760 |
| dice_detected_mean | 0.739 | 0.713–0.763 |
| garden12_recall | 0.312 | 0.077–0.562 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 180/210 = 0.857 | 0.802–0.901 |

## A3D_dysample: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.997 | 0.994–0.998 |
| fracture_sensitivity | 0.962 | 0.947–0.975 |
| fracture_specificity | 0.994 | 0.985–1.000 |
| accuracy_6class | 0.891 | 0.872–0.909 |
| macro_f1 | 0.834 | 0.798–0.863 |
| balanced_accuracy | 0.812 | 0.776–0.847 |
| kappa | 0.856 | 0.831–0.879 |
| dice_fractured_mean | 0.771 | 0.757–0.784 |
| dice_detected_mean | 0.801 | 0.793–0.809 |
| garden12_recall | 0.667 | 0.538–0.786 |
| auc_fracture (DeLong) | 0.997 | 0.995–0.999 |
| accuracy_6class (exact) | 929/1043 = 0.891 | 0.870–0.909 |

## A3D_dysample: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.998 | 0.995–1.000 |
| fracture_sensitivity | 0.952 | 0.917–0.979 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.876 | 0.831–0.918 |
| macro_f1 | 0.791 | 0.706–0.858 |
| balanced_accuracy | 0.764 | 0.699–0.832 |
| kappa | 0.841 | 0.784–0.893 |
| dice_fractured_mean | 0.727 | 0.693–0.756 |
| dice_detected_mean | 0.763 | 0.744–0.782 |
| garden12_recall | 0.312 | 0.091–0.562 |
| auc_fracture (DeLong) | 0.998 | 0.996–1.000 |
| accuracy_6class (exact) | 184/210 = 0.876 | 0.824–0.918 |

## A3F_dual_encoder: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.968 | 0.954–0.981 |
| fracture_specificity | 0.992 | 0.981–1.000 |
| accuracy_6class | 0.872 | 0.851–0.891 |
| macro_f1 | 0.793 | 0.757–0.828 |
| balanced_accuracy | 0.770 | 0.731–0.809 |
| kappa | 0.830 | 0.804–0.855 |
| dice_fractured_mean | 0.767 | 0.753–0.780 |
| dice_detected_mean | 0.793 | 0.784–0.802 |
| garden12_recall | 0.474 | 0.344–0.605 |
| auc_fracture (DeLong) | 0.995 | 0.991–0.998 |
| accuracy_6class (exact) | 909/1043 = 0.872 | 0.850–0.891 |

## A3F_dual_encoder: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.881 | 0.836–0.921 |
| macro_f1 | 0.818 | 0.739–0.878 |
| balanced_accuracy | 0.795 | 0.727–0.859 |
| kappa | 0.848 | 0.792–0.897 |
| dice_fractured_mean | 0.741 | 0.715–0.764 |
| dice_detected_mean | 0.746 | 0.722–0.768 |
| garden12_recall | 0.375 | 0.133–0.615 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 185/210 = 0.881 | 0.829–0.921 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |
| A3D_dysample | 2.68 | OOF (fitted here): 1043 | 0.093 → 0.041 | 0.203 → 0.184 | 0.805 → 0.418 |
| A3D_dysample | 2.68 | test ensemble: 210 | 0.079 → 0.068 | 0.194 → 0.187 | 0.542 → 0.385 |
| A3D_dysample | 2.68 | test fold models: 5 models | 0.120 → 0.045 (SD 0.013 → 0.011) | 0.243 → 0.207 (SD 0.020 → 0.012) | 0.858 → 0.442 (SD 0.054 → 0.021) |
| A3F_dual_encoder | 2.75 | OOF (fitted here): 1043 | 0.107 → 0.029 | 0.225 → 0.195 | 0.851 → 0.435 |
| A3F_dual_encoder | 2.75 | test ensemble: 210 | 0.091 → 0.054 | 0.209 → 0.198 | 0.584 → 0.402 |
| A3F_dual_encoder | 2.75 | test fold models: 5 models | 0.126 → 0.052 (SD 0.009 → 0.015) | 0.254 → 0.214 (SD 0.023 → 0.017) | 0.868 → 0.451 (SD 0.124 → 0.041) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3D_dysample vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.1111 | 0.5556 |
| accuracy_6class | McNemar | +0.007 | 0.4101 | 0.8202 |
| fracture_detection | McNemar (binary fracture decision) | -0.006 | 0.1460 | 0.5556 |
| macro_f1 | randomisation (swap per x-ray) | +0.008 | 0.5385 | 0.8202 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.1286 | 0.5556 |

## A3D_dysample vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.1984 | 0.7938 |
| accuracy_6class | McNemar | +0.010 | 0.7539 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0312 | 0.1562 |
| macro_f1 | randomisation (swap per x-ray) | +0.012 | 0.6709 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.017 | 0.5630 | 1.0000 |

## A3F_dual_encoder vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8602 | 1.0000 |
| accuracy_6class | McNemar | -0.012 | 0.1175 | 0.3524 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.5488 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.032 | 0.0360 | 0.1440 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.009 | 0.0130 | 0.0649 |

## A3F_dual_encoder vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.4492 | 1.0000 |
| accuracy_6class | McNemar | +0.014 | 0.4531 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.039 | 0.1000 | 0.4999 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.003 | 0.5996 | 1.0000 |

## A3D_dysample vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4001 | 1.0000 |
| accuracy_6class | McNemar | +0.002 | 0.8776 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 0.3833 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.004 | 0.7135 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.7516 | 1.0000 |

## A3D_dysample vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.4654 | 1.0000 |
| accuracy_6class | McNemar | +0.019 | 0.3438 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.005 | 0.8646 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.3650 | 1.0000 |

## A3F_dual_encoder vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.6774 | 1.0000 |
| accuracy_6class | McNemar | -0.017 | 0.0328 | 0.1311 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.8238 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.044 | 0.0022 | 0.0110 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.0449 | 0.1347 |

## A3F_dual_encoder vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.6710 | 0.6797 |
| accuracy_6class | McNemar | +0.024 | 0.2266 | 0.6797 |
| fracture_detection | McNemar (binary fracture decision) | +0.029 | 0.0312 | 0.1562 |
| macro_f1 | randomisation (swap per x-ray) | +0.032 | 0.1340 | 0.5359 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.007 | 0.2777 | 0.6797 |

## A3D_dysample vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.1369 | 0.5475 |
| accuracy_6class | McNemar | +0.012 | 0.1753 | 0.5475 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.016 | 0.2735 | 0.5475 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.005 | 0.0035 | 0.0176 |

## A3D_dysample vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.5473 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.024 | 0.0625 | 0.3125 |
| macro_f1 | randomisation (swap per x-ray) | -0.014 | 0.7125 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.011 | 0.1547 | 0.6188 |

## A3F_dual_encoder vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.7207 | 1.0000 |
| accuracy_6class | McNemar | -0.008 | 0.4340 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.002 | 0.8388 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.024 | 0.1592 | 0.6367 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.0652 | 0.3260 |

## A3F_dual_encoder vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5944 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.014 | 0.6197 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.003 | 0.0390 | 0.1948 |
