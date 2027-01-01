# Statistics: A3_text, S12_medsiglip, S10_m0_convnext_unet, A3_geometry

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## A3_text: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.983 | 0.975–0.990 |
| fracture_sensitivity | 0.966 | 0.952–0.979 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.876 | 0.856–0.895 |
| macro_f1 | 0.805 | 0.767–0.838 |
| balanced_accuracy | 0.779 | 0.740–0.816 |
| kappa | 0.836 | 0.810–0.861 |
| dice_fractured_mean | 0.771 | 0.758–0.784 |
| dice_detected_mean | 0.798 | 0.789–0.806 |
| garden12_recall | 0.509 | 0.375–0.635 |
| auc_fracture (DeLong) | 0.983 | 0.976–0.991 |
| accuracy_6class (exact) | 914/1043 = 0.876 | 0.855–0.896 |

## A3_text: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.952 | 0.916–0.986 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.848 | 0.798–0.894 |
| macro_f1 | 0.744 | 0.653–0.815 |
| balanced_accuracy | 0.723 | 0.657–0.788 |
| kappa | 0.804 | 0.741–0.862 |
| dice_fractured_mean | 0.725 | 0.691–0.755 |
| dice_detected_mean | 0.761 | 0.743–0.780 |
| garden12_recall | 0.250 | 0.056–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.996–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

## S12_medsiglip: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.975 | 0.967–0.982 |
| fracture_sensitivity | 0.899 | 0.876–0.920 |
| fracture_specificity | 0.950 | 0.928–0.971 |
| accuracy_6class | 0.794 | 0.770–0.818 |
| macro_f1 | 0.686 | 0.646–0.725 |
| balanced_accuracy | 0.654 | 0.618–0.693 |
| kappa | 0.724 | 0.693–0.755 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.246 | 0.135–0.362 |
| auc_fracture (DeLong) | 0.975 | 0.967–0.983 |
| accuracy_6class (exact) | 828/1043 = 0.794 | 0.768–0.818 |

## S12_medsiglip: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.973 | 0.953–0.988 |
| fracture_sensitivity | 0.903 | 0.849–0.951 |
| fracture_specificity | 0.938 | 0.871–0.986 |
| accuracy_6class | 0.757 | 0.693–0.813 |
| macro_f1 | 0.666 | 0.571–0.743 |
| balanced_accuracy | 0.642 | 0.570–0.716 |
| kappa | 0.687 | 0.609–0.757 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.312 | 0.091–0.545 |
| auc_fracture (DeLong) | 0.973 | 0.956–0.990 |
| accuracy_6class (exact) | 159/210 = 0.757 | 0.693–0.814 |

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

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_text | 0.89 | OOF (fitted here): 1043 | 0.063 → 0.048 | 0.212 → 0.208 | 0.481 → 0.474 |
| A3_text | 0.89 | test ensemble: 210 | 0.095 → 0.062 | 0.215 → 0.209 | 0.442 → 0.420 |
| A3_text | 0.89 | test fold models: 5 models | 0.076 → 0.073 (SD 0.018 → 0.016) | 0.245 → 0.242 (SD 0.030 → 0.034) | 0.518 → 0.512 (SD 0.047 → 0.053) |
| S12_medsiglip | 2.40 | OOF (fitted here): 1043 | 0.133 → 0.027 | 0.334 → 0.301 | 0.906 → 0.605 |
| S12_medsiglip | 2.40 | test ensemble: 210 | 0.149 → 0.066 | 0.392 → 0.344 | 0.856 → 0.651 |
| S12_medsiglip | 2.40 | test fold models: 5 models | 0.201 → 0.079 (SD 0.028 → 0.017) | 0.442 → 0.370 (SD 0.029 → 0.018) | 1.184 → 0.715 (SD 0.060 → 0.020) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3_text vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.011 | 0.0016 | 0.0081 |
| accuracy_6class | McNemar | -0.008 | 0.3317 | 0.6635 |
| fracture_detection | McNemar (binary fracture decision) | -0.007 | 0.1185 | 0.4591 |
| macro_f1 | randomisation (swap per x-ray) | -0.021 | 0.1148 | 0.4591 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.7134 | 0.7134 |

## A3_text vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2811 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.3877 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0312 | 0.1562 |
| macro_f1 | randomisation (swap per x-ray) | -0.035 | 0.3007 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.019 | 0.6456 | 1.0000 |

## A3_text vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.012 | 0.0005 | 0.0027 |
| accuracy_6class | McNemar | -0.012 | 0.0854 | 0.2563 |
| fracture_detection | McNemar (binary fracture decision) | -0.006 | 0.2863 | 0.5444 |
| macro_f1 | randomisation (swap per x-ray) | -0.033 | 0.0088 | 0.0352 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.2722 | 0.5444 |

## A3_text vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7399 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8036 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.041 | 0.1148 | 0.5739 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.009 | 0.2716 | 1.0000 |

## A3_text vs S12_medsiglip: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.009 | 0.0742 | 0.0742 |
| accuracy_6class | McNemar | +0.082 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.056 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.118 | 0.0002 | 0.0004 |

## A3_text vs S12_medsiglip: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.026 | 0.0027 | 0.0082 |
| accuracy_6class | McNemar | +0.090 | 0.0019 | 0.0075 |
| fracture_detection | McNemar (binary fracture decision) | +0.052 | 0.0192 | 0.0384 |
| macro_f1 | randomisation (swap per x-ray) | +0.078 | 0.1316 | 0.1316 |

## S12_medsiglip vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.020 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | -0.090 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.062 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.139 | 0.0002 | 0.0002 |

## S12_medsiglip vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.027 | 0.0021 | 0.0041 |
| accuracy_6class | McNemar | -0.110 | 0.0001 | 0.0004 |
| fracture_detection | McNemar (binary fracture decision) | -0.081 | 0.0001 | 0.0003 |
| macro_f1 | randomisation (swap per x-ray) | -0.113 | 0.0122 | 0.0122 |
