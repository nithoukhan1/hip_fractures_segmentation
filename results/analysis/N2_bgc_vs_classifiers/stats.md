# Statistics: N2_bgc_full, N2_bgc_train, S04_densenet121, S05_efficientnet_b4, S06_convnext_tiny

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## N2_bgc_full: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.992–0.998 |
| fracture_sensitivity | 0.982 | 0.972–0.991 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.885 | 0.865–0.903 |
| macro_f1 | 0.833 | 0.800–0.860 |
| balanced_accuracy | 0.822 | 0.786–0.855 |
| kappa | 0.849 | 0.823–0.873 |
| dice_fractured_mean | 0.781 | 0.768–0.793 |
| dice_detected_mean | 0.795 | 0.785–0.805 |
| garden12_recall | 0.614 | 0.484–0.738 |
| auc_fracture (DeLong) | 0.996 | 0.992–0.999 |
| accuracy_6class (exact) | 923/1043 = 0.885 | 0.864–0.904 |

## N2_bgc_full: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 1.000 | 1.000–1.000 |
| fracture_specificity | 0.954 | 0.896–1.000 |
| accuracy_6class | 0.852 | 0.803–0.897 |
| macro_f1 | 0.768 | 0.680–0.835 |
| balanced_accuracy | 0.751 | 0.684–0.816 |
| kappa | 0.812 | 0.750–0.869 |
| dice_fractured_mean | 0.728 | 0.698–0.756 |
| dice_detected_mean | 0.728 | 0.698–0.756 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 179/210 = 0.852 | 0.797–0.897 |

## N2_bgc_train: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.989–0.998 |
| fracture_sensitivity | 0.976 | 0.965–0.987 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.879 | 0.858–0.898 |
| macro_f1 | 0.821 | 0.785–0.851 |
| balanced_accuracy | 0.806 | 0.768–0.841 |
| kappa | 0.841 | 0.814–0.866 |
| dice_fractured_mean | 0.776 | 0.763–0.789 |
| dice_detected_mean | 0.795 | 0.785–0.805 |
| garden12_recall | 0.596 | 0.462–0.726 |
| auc_fracture (DeLong) | 0.994 | 0.990–0.998 |
| accuracy_6class (exact) | 917/1043 = 0.879 | 0.858–0.898 |

## N2_bgc_train: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.999–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.867 | 0.818–0.910 |
| macro_f1 | 0.787 | 0.702–0.852 |
| balanced_accuracy | 0.765 | 0.697–0.831 |
| kappa | 0.830 | 0.769–0.883 |
| dice_fractured_mean | 0.746 | 0.721–0.768 |
| dice_detected_mean | 0.751 | 0.728–0.772 |
| garden12_recall | 0.375 | 0.133–0.615 |
| auc_fracture (DeLong) | 1.000 | 0.999–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## S04_densenet121: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.992 | 0.987–0.996 |
| fracture_sensitivity | 0.962 | 0.947–0.975 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.868 | 0.846–0.886 |
| macro_f1 | 0.802 | 0.766–0.833 |
| balanced_accuracy | 0.787 | 0.748–0.822 |
| kappa | 0.825 | 0.798–0.850 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.579 | 0.446–0.707 |
| auc_fracture (DeLong) | 0.992 | 0.987–0.996 |
| accuracy_6class (exact) | 905/1043 = 0.868 | 0.846–0.888 |

## S04_densenet121: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.969 | 0.924–1.000 |
| accuracy_6class | 0.857 | 0.804–0.906 |
| macro_f1 | 0.760 | 0.670–0.832 |
| balanced_accuracy | 0.744 | 0.677–0.813 |
| kappa | 0.817 | 0.751–0.878 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.250 | 0.062–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 180/210 = 0.857 | 0.802–0.901 |

## S05_efficientnet_b4: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.990 | 0.985–0.995 |
| fracture_sensitivity | 0.954 | 0.938–0.969 |
| fracture_specificity | 0.975 | 0.958–0.989 |
| accuracy_6class | 0.848 | 0.826–0.868 |
| macro_f1 | 0.755 | 0.717–0.789 |
| balanced_accuracy | 0.740 | 0.701–0.777 |
| kappa | 0.798 | 0.769–0.825 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.386 | 0.268–0.517 |
| auc_fracture (DeLong) | 0.990 | 0.985–0.995 |
| accuracy_6class (exact) | 884/1043 = 0.848 | 0.824–0.869 |

## S05_efficientnet_b4: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.984–0.999 |
| fracture_sensitivity | 0.924 | 0.877–0.966 |
| fracture_specificity | 0.985 | 0.951–1.000 |
| accuracy_6class | 0.810 | 0.755–0.864 |
| macro_f1 | 0.744 | 0.658–0.814 |
| balanced_accuracy | 0.720 | 0.648–0.791 |
| kappa | 0.755 | 0.684–0.823 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.312 | 0.083–0.562 |
| auc_fracture (DeLong) | 0.994 | 0.987–1.000 |
| accuracy_6class (exact) | 170/210 = 0.810 | 0.750–0.860 |

## S06_convnext_tiny: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.990 | 0.984–0.995 |
| fracture_sensitivity | 0.966 | 0.951–0.978 |
| fracture_specificity | 0.978 | 0.962–0.992 |
| accuracy_6class | 0.864 | 0.843–0.884 |
| macro_f1 | 0.784 | 0.746–0.816 |
| balanced_accuracy | 0.763 | 0.725–0.800 |
| kappa | 0.820 | 0.793–0.845 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.474 | 0.339–0.605 |
| auc_fracture (DeLong) | 0.990 | 0.985–0.996 |
| accuracy_6class (exact) | 901/1043 = 0.864 | 0.842–0.884 |

## S06_convnext_tiny: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.999–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.969 | 0.919–1.000 |
| accuracy_6class | 0.848 | 0.796–0.896 |
| macro_f1 | 0.742 | 0.651–0.816 |
| balanced_accuracy | 0.727 | 0.661–0.796 |
| kappa | 0.805 | 0.741–0.865 |
| dice_fractured_mean | n/a | n/a–n/a |
| dice_detected_mean | n/a | n/a–n/a |
| garden12_recall | 0.250 | 0.050–0.500 |
| auc_fracture (DeLong) | 1.000 | 0.999–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| N2_bgc_full | 2.82 | OOF (fitted here): 1043 | 0.103 → 0.029 | 0.219 → 0.190 | 0.827 → 0.413 |
| N2_bgc_full | 2.82 | test ensemble: 210 | 0.102 → 0.058 | 0.229 → 0.198 | 0.579 → 0.394 |
| N2_bgc_full | 2.82 | test fold models: 5 models | 0.138 → 0.073 (SD 0.018 → 0.029) | 0.278 → 0.228 (SD 0.030 → 0.021) | 0.947 → 0.465 (SD 0.102 → 0.038) |
| N2_bgc_train | 3.01 | OOF (fitted here): 1043 | 0.120 → 0.034 | 0.243 → 0.206 | 0.940 → 0.437 |
| N2_bgc_train | 3.01 | test ensemble: 210 | 0.087 → 0.070 | 0.214 → 0.193 | 0.604 → 0.393 |
| N2_bgc_train | 3.01 | test fold models: 5 models | 0.132 → 0.060 (SD 0.014 → 0.011) | 0.262 → 0.218 (SD 0.029 → 0.020) | 0.944 → 0.449 (SD 0.090 → 0.035) |
| S04_densenet121 | 2.44 | OOF (fitted here): 1043 | 0.116 → 0.026 | 0.244 → 0.214 | 0.809 → 0.466 |
| S04_densenet121 | 2.44 | test ensemble: 210 | 0.083 → 0.055 | 0.214 → 0.199 | 0.504 → 0.405 |
| S04_densenet121 | 2.44 | test fold models: 5 models | 0.137 → 0.065 (SD 0.016 → 0.012) | 0.271 → 0.231 (SD 0.035 → 0.025) | 0.852 → 0.484 (SD 0.132 → 0.045) |
| S05_efficientnet_b4 | 3.27 | OOF (fitted here): 1043 | 0.122 → 0.025 | 0.266 → 0.226 | 0.976 → 0.472 |
| S05_efficientnet_b4 | 3.27 | test ensemble: 210 | 0.104 → 0.064 | 0.276 → 0.254 | 0.674 → 0.493 |
| S05_efficientnet_b4 | 3.27 | test fold models: 5 models | 0.166 → 0.066 (SD 0.014 → 0.005) | 0.343 → 0.277 (SD 0.024 → 0.014) | 1.171 → 0.544 (SD 0.209 → 0.048) |
| S06_convnext_tiny | 3.43 | OOF (fitted here): 1043 | 0.127 → 0.046 | 0.259 → 0.215 | 1.130 → 0.459 |
| S06_convnext_tiny | 3.43 | test ensemble: 210 | 0.102 → 0.066 | 0.239 → 0.214 | 0.730 → 0.436 |
| S06_convnext_tiny | 3.43 | test fold models: 5 models | 0.156 → 0.066 (SD 0.014 → 0.013) | 0.311 → 0.252 (SD 0.031 → 0.019) | 1.323 → 0.522 (SD 0.089 → 0.024) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S05_efficientnet_b4: 1 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.

## N2_bgc_full vs S04_densenet121: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0334 | 0.0984 |
| accuracy_6class | McNemar | +0.017 | 0.0535 | 0.0984 |
| fracture_detection | McNemar (binary fracture decision) | +0.013 | 0.0125 | 0.0502 |
| macro_f1 | randomisation (swap per x-ray) | +0.030 | 0.0328 | 0.0984 |

## N2_bgc_full vs S04_densenet121: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.8242 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.008 | 0.8168 | 1.0000 |

## N2_bgc_full vs S05_efficientnet_b4: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0193 | 0.0193 |
| accuracy_6class | McNemar | +0.037 | 0.0001 | 0.0004 |
| fracture_detection | McNemar (binary fracture decision) | +0.021 | 0.0005 | 0.0009 |
| macro_f1 | randomisation (swap per x-ray) | +0.077 | 0.0002 | 0.0006 |

## N2_bgc_full vs S05_efficientnet_b4: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0750 | 0.2249 |
| accuracy_6class | McNemar | +0.043 | 0.1628 | 0.3255 |
| fracture_detection | McNemar (binary fracture decision) | +0.043 | 0.0352 | 0.1406 |
| macro_f1 | randomisation (swap per x-ray) | +0.024 | 0.5805 | 0.5805 |

## N2_bgc_full vs S06_convnext_tiny: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0103 | 0.0276 |
| accuracy_6class | McNemar | +0.021 | 0.0092 | 0.0276 |
| fracture_detection | McNemar (binary fracture decision) | +0.012 | 0.0146 | 0.0276 |
| macro_f1 | randomisation (swap per x-ray) | +0.049 | 0.0012 | 0.0048 |

## N2_bgc_full vs S06_convnext_tiny: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2833 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.026 | 0.4111 | 1.0000 |

## N2_bgc_train vs S04_densenet121: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.2663 | 0.5843 |
| accuracy_6class | McNemar | +0.012 | 0.2127 | 0.5843 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.0525 | 0.2099 |
| macro_f1 | randomisation (swap per x-ray) | +0.019 | 0.1948 | 0.5843 |

## N2_bgc_train vs S04_densenet121: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.3146 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.7905 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.6250 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.027 | 0.4307 | 1.0000 |

## N2_bgc_train vs S05_efficientnet_b4: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.1332 | 0.1332 |
| accuracy_6class | McNemar | +0.032 | 0.0009 | 0.0028 |
| fracture_detection | McNemar (binary fracture decision) | +0.017 | 0.0021 | 0.0042 |
| macro_f1 | randomisation (swap per x-ray) | +0.065 | 0.0002 | 0.0008 |

## N2_bgc_train vs S05_efficientnet_b4: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0556 | 0.1283 |
| accuracy_6class | McNemar | +0.057 | 0.0428 | 0.1283 |
| fracture_detection | McNemar (binary fracture decision) | +0.048 | 0.0063 | 0.0254 |
| macro_f1 | randomisation (swap per x-ray) | +0.043 | 0.3041 | 0.3041 |

## N2_bgc_train vs S06_convnext_tiny: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0598 | 0.1795 |
| accuracy_6class | McNemar | +0.015 | 0.0599 | 0.1795 |
| fracture_detection | McNemar (binary fracture decision) | +0.009 | 0.1221 | 0.1795 |
| macro_f1 | randomisation (swap per x-ray) | +0.037 | 0.0068 | 0.0272 |

## N2_bgc_train vs S06_convnext_tiny: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.019 | 0.3438 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.045 | 0.0950 | 0.3799 |
