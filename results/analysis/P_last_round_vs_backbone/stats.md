# Statistics: S10_m0_convnext_unet, A3_geometry, S10_selfpretrain, A3_selfpretrain, S10_elr, A3_elr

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

## S10_selfpretrain: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.978 | 0.966–0.988 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.881 | 0.861–0.899 |
| macro_f1 | 0.827 | 0.792–0.855 |
| balanced_accuracy | 0.814 | 0.775–0.847 |
| kappa | 0.844 | 0.817–0.867 |
| dice_fractured_mean | 0.779 | 0.766–0.790 |
| dice_detected_mean | 0.796 | 0.787–0.805 |
| garden12_recall | 0.596 | 0.468–0.719 |
| auc_fracture (DeLong) | 0.995 | 0.992–0.998 |
| accuracy_6class (exact) | 919/1043 = 0.881 | 0.860–0.900 |

## S10_selfpretrain: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.999–1.000 |
| fracture_sensitivity | 1.000 | 1.000–1.000 |
| fracture_specificity | 0.954 | 0.896–1.000 |
| accuracy_6class | 0.843 | 0.792–0.892 |
| macro_f1 | 0.762 | 0.673–0.835 |
| balanced_accuracy | 0.748 | 0.677–0.818 |
| kappa | 0.800 | 0.737–0.862 |
| dice_fractured_mean | 0.738 | 0.713–0.762 |
| dice_detected_mean | 0.738 | 0.713–0.762 |
| garden12_recall | 0.375 | 0.143–0.625 |
| auc_fracture (DeLong) | 1.000 | 1.000–1.000 |
| accuracy_6class (exact) | 177/210 = 0.843 | 0.786–0.889 |

## A3_selfpretrain: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.990–0.997 |
| fracture_sensitivity | 0.974 | 0.960–0.984 |
| fracture_specificity | 0.978 | 0.959–0.992 |
| accuracy_6class | 0.867 | 0.845–0.885 |
| macro_f1 | 0.808 | 0.773–0.838 |
| balanced_accuracy | 0.794 | 0.758–0.828 |
| kappa | 0.824 | 0.796–0.848 |
| dice_fractured_mean | 0.767 | 0.753–0.779 |
| dice_detected_mean | 0.788 | 0.778–0.797 |
| garden12_recall | 0.561 | 0.429–0.689 |
| auc_fracture (DeLong) | 0.994 | 0.990–0.997 |
| accuracy_6class (exact) | 904/1043 = 0.867 | 0.845–0.887 |

## A3_selfpretrain: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.995–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.969 | 0.921–1.000 |
| accuracy_6class | 0.862 | 0.812–0.907 |
| macro_f1 | 0.785 | 0.701–0.849 |
| balanced_accuracy | 0.760 | 0.690–0.829 |
| kappa | 0.823 | 0.760–0.880 |
| dice_fractured_mean | 0.735 | 0.708–0.760 |
| dice_detected_mean | 0.745 | 0.722–0.768 |
| garden12_recall | 0.375 | 0.125–0.625 |
| auc_fracture (DeLong) | 0.999 | 0.996–1.000 |
| accuracy_6class (exact) | 181/210 = 0.862 | 0.808–0.906 |

## S10_elr: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.992 | 0.985–0.997 |
| fracture_sensitivity | 0.981 | 0.970–0.990 |
| fracture_specificity | 0.986 | 0.973–0.997 |
| accuracy_6class | 0.873 | 0.853–0.892 |
| macro_f1 | 0.814 | 0.779–0.845 |
| balanced_accuracy | 0.802 | 0.763–0.837 |
| kappa | 0.834 | 0.807–0.857 |
| dice_fractured_mean | 0.775 | 0.763–0.788 |
| dice_detected_mean | 0.790 | 0.780–0.800 |
| garden12_recall | 0.614 | 0.490–0.741 |
| auc_fracture (DeLong) | 0.992 | 0.986–0.997 |
| accuracy_6class (exact) | 911/1043 = 0.873 | 0.852–0.893 |

## S10_elr: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.998–1.000 |
| fracture_sensitivity | 1.000 | 1.000–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.867 | 0.819–0.909 |
| macro_f1 | 0.797 | 0.714–0.859 |
| balanced_accuracy | 0.777 | 0.705–0.846 |
| kappa | 0.830 | 0.771–0.883 |
| dice_fractured_mean | 0.732 | 0.705–0.757 |
| dice_detected_mean | 0.732 | 0.705–0.757 |
| garden12_recall | 0.500 | 0.250–0.750 |
| auc_fracture (DeLong) | 1.000 | 0.999–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## A3_elr: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.993 | 0.989–0.997 |
| fracture_sensitivity | 0.974 | 0.961–0.985 |
| fracture_specificity | 0.981 | 0.965–0.994 |
| accuracy_6class | 0.868 | 0.846–0.887 |
| macro_f1 | 0.792 | 0.754–0.825 |
| balanced_accuracy | 0.775 | 0.737–0.812 |
| kappa | 0.825 | 0.798–0.851 |
| dice_fractured_mean | 0.764 | 0.751–0.776 |
| dice_detected_mean | 0.785 | 0.775–0.794 |
| garden12_recall | 0.491 | 0.360–0.625 |
| auc_fracture (DeLong) | 0.993 | 0.989–0.997 |
| accuracy_6class (exact) | 905/1043 = 0.868 | 0.846–0.888 |

## A3_elr: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.998 | 0.995–1.000 |
| fracture_sensitivity | 0.931 | 0.889–0.966 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.857 | 0.808–0.902 |
| macro_f1 | 0.766 | 0.681–0.834 |
| balanced_accuracy | 0.739 | 0.674–0.806 |
| kappa | 0.816 | 0.754–0.872 |
| dice_fractured_mean | 0.706 | 0.667–0.741 |
| dice_detected_mean | 0.758 | 0.737–0.778 |
| garden12_recall | 0.250 | 0.059–0.500 |
| auc_fracture (DeLong) | 0.998 | 0.996–1.000 |
| accuracy_6class (exact) | 180/210 = 0.857 | 0.802–0.901 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |
| S10_selfpretrain | 3.09 | OOF (fitted here): 1043 | 0.107 → 0.031 | 0.228 → 0.196 | 0.941 → 0.434 |
| S10_selfpretrain | 3.09 | test ensemble: 210 | 0.100 → 0.064 | 0.218 → 0.191 | 0.533 → 0.381 |
| S10_selfpretrain | 3.09 | test fold models: 5 models | 0.131 → 0.064 (SD 0.006 → 0.011) | 0.269 → 0.220 (SD 0.015 → 0.017) | 0.928 → 0.443 (SD 0.102 → 0.029) |
| A3_selfpretrain | 2.63 | OOF (fitted here): 1043 | 0.115 → 0.031 | 0.242 → 0.207 | 0.851 → 0.455 |
| A3_selfpretrain | 2.63 | test ensemble: 210 | 0.084 → 0.046 | 0.216 → 0.208 | 0.631 → 0.435 |
| A3_selfpretrain | 2.63 | test fold models: 5 models | 0.128 → 0.057 (SD 0.011 → 0.009) | 0.262 → 0.229 (SD 0.017 → 0.008) | 0.938 → 0.489 (SD 0.047 → 0.016) |
| S10_elr | 4.46 | OOF (fitted here): 1043 | 0.125 → 0.042 | 0.254 → 0.210 | 1.558 → 0.482 |
| S10_elr | 4.46 | test ensemble: 210 | 0.100 → 0.078 | 0.224 → 0.198 | 0.740 → 0.416 |
| S10_elr | 4.46 | test fold models: 5 models | 0.145 → 0.065 (SD 0.012 → 0.007) | 0.281 → 0.232 (SD 0.028 → 0.018) | 1.613 → 0.513 (SD 0.188 → 0.036) |
| A3_elr | 3.89 | OOF (fitted here): 1043 | 0.126 → 0.031 | 0.255 → 0.218 | 1.433 → 0.510 |
| A3_elr | 3.89 | test ensemble: 210 | 0.083 → 0.095 | 0.207 → 0.211 | 0.815 → 0.448 |
| A3_elr | 3.89 | test fold models: 5 models | 0.136 → 0.053 (SD 0.018 → 0.015) | 0.272 → 0.233 (SD 0.038 → 0.028) | 1.486 → 0.526 (SD 0.226 → 0.062) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S10_elr: 5 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.
A3_elr: 4 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.

## A3_selfpretrain vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.6398 | 1.0000 |
| accuracy_6class | McNemar | -0.017 | 0.0535 | 0.2142 |
| fracture_detection | McNemar (binary fracture decision) | -0.004 | 0.5034 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.018 | 0.2757 | 0.8272 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.0001 | 0.0007 |

## A3_selfpretrain vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2407 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.2500 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.006 | 0.8300 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.008 | 0.3515 | 1.0000 |

## A3_elr vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.5063 | 1.0000 |
| accuracy_6class | McNemar | -0.016 | 0.0430 | 0.1289 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.6291 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.033 | 0.0156 | 0.0624 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0000 | 0.0000 |

## A3_elr vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2767 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.7905 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.043 | 0.0039 | 0.0195 |
| macro_f1 | randomisation (swap per x-ray) | -0.013 | 0.7177 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.038 | 0.3394 | 1.0000 |

## A3_selfpretrain vs S10_selfpretrain: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4700 | 0.8097 |
| accuracy_6class | McNemar | -0.014 | 0.0912 | 0.3647 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 0.4049 | 0.8097 |
| macro_f1 | randomisation (swap per x-ray) | -0.019 | 0.1600 | 0.4799 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0001 | 0.0006 |

## A3_selfpretrain vs S10_selfpretrain: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.1826 | 0.9128 |
| accuracy_6class | McNemar | +0.019 | 0.4545 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.022 | 0.4771 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.003 | 1.0000 | 1.0000 |

## A3_elr vs S10_elr: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.4694 | 0.9388 |
| accuracy_6class | McNemar | -0.006 | 0.5666 | 0.9388 |
| fracture_detection | McNemar (binary fracture decision) | -0.007 | 0.1671 | 0.5012 |
| macro_f1 | randomisation (swap per x-ray) | -0.022 | 0.1216 | 0.4863 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.011 | 0.0004 | 0.0021 |

## A3_elr vs S10_elr: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4026 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8145 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.043 | 0.0117 | 0.0586 |
| macro_f1 | randomisation (swap per x-ray) | -0.031 | 0.3949 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.026 | 0.8699 | 1.0000 |

## A3_selfpretrain vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.002 | 0.3079 | 0.6158 |
| accuracy_6class | McNemar | -0.022 | 0.0086 | 0.0342 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.7011 | 0.7011 |
| macro_f1 | randomisation (swap per x-ray) | -0.030 | 0.0522 | 0.1566 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.0001 | 0.0003 |

## A3_selfpretrain vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.6724 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.3750 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.001 | 0.9680 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.4628 | 1.0000 |

## A3_elr vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.002 | 0.1862 | 0.3723 |
| accuracy_6class | McNemar | -0.021 | 0.0062 | 0.0187 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.8036 | 0.8036 |
| macro_f1 | randomisation (swap per x-ray) | -0.045 | 0.0018 | 0.0072 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.013 | 0.0000 | 0.0000 |

## A3_elr vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.5466 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.6072 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.020 | 0.4947 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.028 | 0.0269 | 0.1346 |

## S10_selfpretrain vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7325 | 1.0000 |
| accuracy_6class | McNemar | -0.003 | 0.7877 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.001 | 0.9420 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.8137 | 1.0000 |

## S10_selfpretrain vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.3688 | 1.0000 |
| accuracy_6class | McNemar | -0.024 | 0.3323 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.6250 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.017 | 0.6357 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.0889 | 0.4443 |

## S10_elr vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.003 | 0.1309 | 0.6546 |
| accuracy_6class | McNemar | -0.011 | 0.1925 | 0.7537 |
| fracture_detection | McNemar (binary fracture decision) | +0.004 | 0.3877 | 0.7754 |
| macro_f1 | randomisation (swap per x-ray) | -0.011 | 0.4019 | 0.7754 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.1884 | 0.7537 |

## S10_elr vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8604 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.018 | 0.5947 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0085 | 0.0423 |
