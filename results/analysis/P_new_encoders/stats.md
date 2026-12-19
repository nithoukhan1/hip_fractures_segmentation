# Statistics: A3_swinb, A3_mambavision, S10_m0_convnext_unet, A3_geometry

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## A3_swinb: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.997 | 0.994–0.999 |
| fracture_sensitivity | 0.981 | 0.970–0.991 |
| fracture_specificity | 0.972 | 0.954–0.988 |
| accuracy_6class | 0.873 | 0.852–0.893 |
| macro_f1 | 0.808 | 0.771–0.840 |
| balanced_accuracy | 0.799 | 0.761–0.834 |
| kappa | 0.834 | 0.805–0.859 |
| dice_fractured_mean | 0.778 | 0.764–0.790 |
| dice_detected_mean | 0.793 | 0.783–0.802 |
| garden12_recall | 0.614 | 0.479–0.745 |
| auc_fracture (DeLong) | 0.997 | 0.995–0.999 |
| accuracy_6class (exact) | 911/1043 = 0.873 | 0.852–0.893 |

## A3_swinb: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.938 | 0.881–0.986 |
| accuracy_6class | 0.871 | 0.822–0.917 |
| macro_f1 | 0.815 | 0.739–0.877 |
| balanced_accuracy | 0.801 | 0.732–0.865 |
| kappa | 0.837 | 0.775–0.894 |
| dice_fractured_mean | 0.732 | 0.705–0.757 |
| dice_detected_mean | 0.738 | 0.713–0.761 |
| garden12_recall | 0.438 | 0.182–0.688 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 183/210 = 0.871 | 0.818–0.914 |

## A3_mambavision: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.991 | 0.986–0.995 |
| fracture_sensitivity | 0.960 | 0.945–0.974 |
| fracture_specificity | 0.972 | 0.955–0.988 |
| accuracy_6class | 0.854 | 0.832–0.875 |
| macro_f1 | 0.786 | 0.749–0.818 |
| balanced_accuracy | 0.772 | 0.733–0.809 |
| kappa | 0.808 | 0.779–0.835 |
| dice_fractured_mean | 0.756 | 0.742–0.770 |
| dice_detected_mean | 0.788 | 0.779–0.797 |
| garden12_recall | 0.544 | 0.414–0.667 |
| auc_fracture (DeLong) | 0.991 | 0.986–0.996 |
| accuracy_6class (exact) | 891/1043 = 0.854 | 0.831–0.875 |

## A3_mambavision: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.952 | 0.911–0.986 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.848 | 0.797–0.894 |
| macro_f1 | 0.790 | 0.706–0.854 |
| balanced_accuracy | 0.757 | 0.684–0.828 |
| kappa | 0.805 | 0.740–0.863 |
| dice_fractured_mean | 0.708 | 0.675–0.739 |
| dice_detected_mean | 0.744 | 0.722–0.765 |
| garden12_recall | 0.500 | 0.250–0.750 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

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
| A3_swinb | 3.12 | OOF (fitted here): 1043 | 0.114 → 0.040 | 0.237 → 0.198 | 0.939 → 0.428 |
| A3_swinb | 3.12 | test ensemble: 210 | 0.083 → 0.095 | 0.208 → 0.196 | 0.507 → 0.376 |
| A3_swinb | 3.12 | test fold models: 5 models | 0.141 → 0.070 (SD 0.017 → 0.010) | 0.277 → 0.225 (SD 0.027 → 0.020) | 1.025 → 0.460 (SD 0.151 → 0.046) |
| A3_mambavision | 2.49 | OOF (fitted here): 1043 | 0.125 → 0.032 | 0.264 → 0.227 | 0.809 → 0.469 |
| A3_mambavision | 2.49 | test ensemble: 210 | 0.072 → 0.092 | 0.196 → 0.197 | 0.451 → 0.391 |
| A3_mambavision | 2.49 | test fold models: 5 models | 0.119 → 0.063 (SD 0.025 → 0.012) | 0.252 → 0.218 (SD 0.042 → 0.037) | 0.727 → 0.438 (SD 0.194 → 0.075) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

p (Holm, family): p_holm_family: Holm across the 4 compared pairs, each endpoint and scope separately (an endpoint counts only where it was tested).

## A3_swinb vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.1728 | 0.8642 | 0.5185 |
| accuracy_6class | McNemar | -0.011 | 0.2480 | 0.8642 | 0.2480 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.017 | 0.2136 | 0.8642 | 0.2136 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.3811 | 0.8642 | 0.7622 |

## A3_swinb vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4040 | 0.9250 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.019 | 0.1250 | 0.5739 | 0.3750 |
| macro_f1 | randomisation (swap per x-ray) | +0.036 | 0.3083 | 0.9250 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.011 | 0.1148 | 0.5739 | 0.2296 |

## A3_mambavision vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.003 | 0.1901 | 0.1901 | 0.5185 |
| accuracy_6class | McNemar | -0.030 | 0.0012 | 0.0047 | 0.0035 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.0059 | 0.0178 | 0.0237 |
| macro_f1 | randomisation (swap per x-ray) | -0.039 | 0.0146 | 0.0292 | 0.0438 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.020 | 0.0000 | 0.0001 | 0.0001 |

## A3_mambavision vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.4138 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.5034 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0312 | 0.1250 | 0.1250 |
| macro_f1 | randomisation (swap per x-ray) | +0.011 | 0.7419 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.035 | 0.0020 | 0.0098 | 0.0065 |

## A3_swinb vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4736 | 1.0000 | 0.5185 |
| accuracy_6class | McNemar | -0.015 | 0.0888 | 0.3551 | 0.1776 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.029 | 0.0380 | 0.1900 | 0.0760 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.6765 | 1.0000 | 0.7622 |

## A3_swinb vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8859 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.014 | 0.6476 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.6875 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.029 | 0.3757 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.1246 | 0.6232 | 0.2296 |

## A3_mambavision vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.004 | 0.0994 | 0.0994 | 0.3976 |
| accuracy_6class | McNemar | -0.035 | 0.0003 | 0.0013 | 0.0010 |
| fracture_detection | McNemar (binary fracture decision) | -0.013 | 0.0336 | 0.0671 | 0.1007 |
| macro_f1 | randomisation (swap per x-ray) | -0.051 | 0.0006 | 0.0018 | 0.0024 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.021 | 0.0004 | 0.0015 | 0.0011 |

## A3_mambavision vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7067 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8450 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.004 | 0.9052 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.026 | 0.0016 | 0.0082 | 0.0065 |
