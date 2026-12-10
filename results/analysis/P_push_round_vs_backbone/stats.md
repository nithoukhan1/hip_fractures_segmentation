# Statistics: S10_m0_convnext_unet, A3_geometry, A3A_attention_pool, A3S_shape_encoder, A3_geometry_1152, A3_geometry_e100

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

## A3A_attention_pool: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.993 | 0.988–0.997 |
| fracture_sensitivity | 0.972 | 0.959–0.984 |
| fracture_specificity | 0.989 | 0.977–0.997 |
| accuracy_6class | 0.878 | 0.858–0.896 |
| macro_f1 | 0.811 | 0.777–0.841 |
| balanced_accuracy | 0.794 | 0.759–0.828 |
| kappa | 0.839 | 0.813–0.863 |
| dice_fractured_mean | 0.770 | 0.757–0.783 |
| dice_detected_mean | 0.792 | 0.783–0.802 |
| garden12_recall | 0.561 | 0.437–0.690 |
| auc_fracture (DeLong) | 0.993 | 0.988–0.998 |
| accuracy_6class (exact) | 916/1043 = 0.878 | 0.857–0.897 |

## A3A_attention_pool: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.979 | 0.952–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.881 | 0.837–0.921 |
| macro_f1 | 0.810 | 0.731–0.872 |
| balanced_accuracy | 0.787 | 0.721–0.851 |
| kappa | 0.848 | 0.793–0.898 |
| dice_fractured_mean | 0.738 | 0.710–0.763 |
| dice_detected_mean | 0.753 | 0.732–0.774 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 185/210 = 0.881 | 0.829–0.921 |

## A3S_shape_encoder: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.969 | 0.956–0.981 |
| fracture_specificity | 0.989 | 0.977–0.997 |
| accuracy_6class | 0.884 | 0.864–0.902 |
| macro_f1 | 0.820 | 0.785–0.850 |
| balanced_accuracy | 0.797 | 0.761–0.831 |
| kappa | 0.847 | 0.821–0.870 |
| dice_fractured_mean | 0.770 | 0.757–0.783 |
| dice_detected_mean | 0.794 | 0.785–0.803 |
| garden12_recall | 0.544 | 0.415–0.673 |
| auc_fracture (DeLong) | 0.995 | 0.992–0.999 |
| accuracy_6class (exact) | 922/1043 = 0.884 | 0.863–0.903 |

## A3S_shape_encoder: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.998 | 0.993–1.000 |
| fracture_sensitivity | 0.966 | 0.932–0.993 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.848 | 0.798–0.892 |
| macro_f1 | 0.758 | 0.678–0.829 |
| balanced_accuracy | 0.741 | 0.676–0.809 |
| kappa | 0.804 | 0.742–0.861 |
| dice_fractured_mean | 0.731 | 0.701–0.759 |
| dice_detected_mean | 0.757 | 0.737–0.776 |
| garden12_recall | 0.250 | 0.059–0.500 |
| auc_fracture (DeLong) | 0.998 | 0.994–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

## A3_geometry_1152: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.992–0.998 |
| fracture_sensitivity | 0.966 | 0.952–0.979 |
| fracture_specificity | 0.989 | 0.976–0.997 |
| accuracy_6class | 0.879 | 0.860–0.898 |
| macro_f1 | 0.817 | 0.781–0.848 |
| balanced_accuracy | 0.795 | 0.756–0.830 |
| kappa | 0.840 | 0.814–0.864 |
| dice_fractured_mean | 0.767 | 0.754–0.780 |
| dice_detected_mean | 0.794 | 0.786–0.802 |
| garden12_recall | 0.579 | 0.450–0.707 |
| auc_fracture (DeLong) | 0.996 | 0.993–0.998 |
| accuracy_6class (exact) | 917/1043 = 0.879 | 0.858–0.898 |

## A3_geometry_1152: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.945 | 0.903–0.979 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.817–0.911 |
| macro_f1 | 0.809 | 0.732–0.873 |
| balanced_accuracy | 0.780 | 0.712–0.847 |
| kappa | 0.829 | 0.766–0.885 |
| dice_fractured_mean | 0.724 | 0.688–0.755 |
| dice_detected_mean | 0.767 | 0.748–0.785 |
| garden12_recall | 0.375 | 0.133–0.615 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## A3_geometry_e100: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.993 | 0.988–0.997 |
| fracture_sensitivity | 0.965 | 0.951–0.978 |
| fracture_specificity | 0.981 | 0.965–0.994 |
| accuracy_6class | 0.873 | 0.853–0.893 |
| macro_f1 | 0.810 | 0.774–0.841 |
| balanced_accuracy | 0.789 | 0.752–0.825 |
| kappa | 0.833 | 0.806–0.858 |
| dice_fractured_mean | 0.772 | 0.759–0.785 |
| dice_detected_mean | 0.801 | 0.793–0.809 |
| garden12_recall | 0.561 | 0.431–0.689 |
| auc_fracture (DeLong) | 0.993 | 0.988–0.997 |
| accuracy_6class (exact) | 911/1043 = 0.873 | 0.852–0.893 |

## A3_geometry_e100: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.979 | 0.952–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.817–0.910 |
| macro_f1 | 0.780 | 0.696–0.847 |
| balanced_accuracy | 0.756 | 0.689–0.823 |
| kappa | 0.829 | 0.766–0.883 |
| dice_fractured_mean | 0.729 | 0.700–0.756 |
| dice_detected_mean | 0.745 | 0.720–0.767 |
| garden12_recall | 0.312 | 0.091–0.562 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |
| A3A_attention_pool | 2.91 | OOF (fitted here): 1043 | 0.100 → 0.023 | 0.216 → 0.192 | 0.917 → 0.445 |
| A3A_attention_pool | 2.91 | test ensemble: 210 | 0.078 → 0.069 | 0.196 → 0.191 | 0.615 → 0.402 |
| A3A_attention_pool | 2.91 | test fold models: 5 models | 0.123 → 0.063 (SD 0.015 → 0.019) | 0.244 → 0.207 (SD 0.026 → 0.016) | 0.925 → 0.449 (SD 0.066 → 0.028) |
| A3S_shape_encoder | 2.78 | OOF (fitted here): 1043 | 0.097 → 0.026 | 0.214 → 0.187 | 0.806 → 0.408 |
| A3S_shape_encoder | 2.78 | test ensemble: 210 | 0.091 → 0.056 | 0.193 → 0.181 | 0.523 → 0.376 |
| A3S_shape_encoder | 2.78 | test fold models: 5 models | 0.119 → 0.051 (SD 0.016 → 0.007) | 0.240 → 0.206 (SD 0.030 → 0.024) | 0.854 → 0.435 (SD 0.174 → 0.055) |
| A3_geometry_1152 | 2.58 | OOF (fitted here): 1043 | 0.095 → 0.031 | 0.214 → 0.186 | 0.748 → 0.413 |
| A3_geometry_1152 | 2.58 | test ensemble: 210 | 0.091 → 0.067 | 0.191 → 0.188 | 0.533 → 0.381 |
| A3_geometry_1152 | 2.58 | test fold models: 5 models | 0.121 → 0.058 (SD 0.009 → 0.013) | 0.243 → 0.210 (SD 0.017 → 0.012) | 0.844 → 0.444 (SD 0.056 → 0.020) |
| A3_geometry_e100 | 3.04 | OOF (fitted here): 1043 | 0.112 → 0.043 | 0.232 → 0.197 | 0.942 → 0.435 |
| A3_geometry_e100 | 3.04 | test ensemble: 210 | 0.090 → 0.069 | 0.215 → 0.201 | 0.635 → 0.409 |
| A3_geometry_e100 | 3.04 | test fold models: 5 models | 0.132 → 0.069 (SD 0.022 → 0.008) | 0.265 → 0.223 (SD 0.038 → 0.025) | 1.016 → 0.467 (SD 0.171 → 0.048) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3A_attention_pool vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4708 | 1.0000 |
| accuracy_6class | McNemar | -0.006 | 0.4709 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.014 | 0.2595 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.0221 | 0.1106 |

## A3A_attention_pool vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3894 | 1.0000 |
| accuracy_6class | McNemar | +0.014 | 0.5078 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.5000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.031 | 0.2733 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.6315 | 1.0000 |

## A3A_attention_pool vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.002 | 0.2733 | 0.8198 |
| accuracy_6class | McNemar | -0.011 | 0.1925 | 0.7701 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.026 | 0.0474 | 0.2370 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.3987 | 0.8198 |

## A3A_attention_pool vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8144 | 1.0000 |
| accuracy_6class | McNemar | +0.024 | 0.2266 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.2891 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.024 | 0.3327 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.004 | 0.6684 | 1.0000 |

## A3S_shape_encoder vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.5328 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.6291 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.006 | 0.6567 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.0231 | 0.1154 |

## A3S_shape_encoder vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.002 | 0.2476 | 0.9902 |
| accuracy_6class | McNemar | -0.019 | 0.3877 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.019 | 0.1250 | 0.6250 |
| macro_f1 | randomisation (swap per x-ray) | -0.021 | 0.5433 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.6329 | 1.0000 |

## A3S_shape_encoder vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7757 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 0.5758 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.8318 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.018 | 0.1508 | 0.7538 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.3967 | 1.0000 |

## A3S_shape_encoder vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3887 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8036 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7539 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.027 | 0.3241 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.003 | 0.6037 | 1.0000 |

## A3_geometry_1152 vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4368 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 0.6254 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 0.3593 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.009 | 0.5341 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.009 | 0.0097 | 0.0485 |

## A3_geometry_1152 vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.4795 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.033 | 0.0156 | 0.0781 |
| macro_f1 | randomisation (swap per x-ray) | +0.030 | 0.3595 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.019 | 0.6357 | 1.0000 |

## A3_geometry_1152 vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.9867 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.2451 | 0.7352 |
| fracture_detection | McNemar (binary fracture decision) | -0.004 | 0.5235 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.021 | 0.1182 | 0.5909 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.1554 | 0.6215 |

## A3_geometry_1152 vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.4496 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.8145 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.023 | 0.4375 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.3917 | 1.0000 |

## A3_geometry_e100 vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.002 | 0.2711 | 0.8001 |
| accuracy_6class | McNemar | -0.011 | 0.2000 | 0.8001 |
| fracture_detection | McNemar (binary fracture decision) | -0.009 | 0.0636 | 0.3178 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.2324 | 0.8001 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.6820 | 0.8001 |

## A3_geometry_e100 vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2878 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.5000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.001 | 0.8228 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.014 | 0.5900 | 1.0000 |

## A3_geometry_e100 vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.003 | 0.0465 | 0.1860 |
| accuracy_6class | McNemar | -0.015 | 0.0559 | 0.1860 |
| fracture_detection | McNemar (binary fracture decision) | -0.008 | 0.1516 | 0.3032 |
| macro_f1 | randomisation (swap per x-ray) | -0.028 | 0.0294 | 0.1470 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.005 | 0.2207 | 0.3032 |

## A3_geometry_e100 vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7743 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.7744 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.2891 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.006 | 0.8152 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.6385 | 1.0000 |
