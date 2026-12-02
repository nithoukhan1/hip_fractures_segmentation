# Statistics: S10_m0_convnext_unet, A1_m0_deletion, N1_segzoom, S01_yolov8s_seg_1024, S09_segformer_b2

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

## A1_m0_deletion: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.990–0.997 |
| fracture_sensitivity | 0.971 | 0.957–0.982 |
| fracture_specificity | 0.989 | 0.976–0.997 |
| accuracy_6class | 0.883 | 0.862–0.902 |
| macro_f1 | 0.825 | 0.791–0.855 |
| balanced_accuracy | 0.811 | 0.774–0.844 |
| kappa | 0.846 | 0.819–0.870 |
| dice_fractured_mean | 0.778 | 0.765–0.790 |
| dice_detected_mean | 0.802 | 0.794–0.809 |
| garden12_recall | 0.614 | 0.480–0.738 |
| auc_fracture (DeLong) | 0.994 | 0.991–0.998 |
| accuracy_6class (exact) | 921/1043 = 0.883 | 0.862–0.902 |

## A1_m0_deletion: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.999–1.000 |
| fracture_sensitivity | 1.000 | 1.000–1.000 |
| fracture_specificity | 0.938 | 0.875–0.986 |
| accuracy_6class | 0.852 | 0.797–0.899 |
| macro_f1 | 0.783 | 0.695–0.852 |
| balanced_accuracy | 0.763 | 0.690–0.832 |
| kappa | 0.812 | 0.744–0.870 |
| dice_fractured_mean | 0.738 | 0.712–0.762 |
| dice_detected_mean | 0.738 | 0.712–0.762 |
| garden12_recall | 0.438 | 0.182–0.692 |
| auc_fracture (DeLong) | 1.000 | 0.999–1.000 |
| accuracy_6class (exact) | 179/210 = 0.852 | 0.797–0.897 |

## N1_segzoom: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.972 | 0.959–0.984 |
| fracture_specificity | 0.986 | 0.972–0.997 |
| accuracy_6class | 0.885 | 0.865–0.903 |
| macro_f1 | 0.833 | 0.799–0.862 |
| balanced_accuracy | 0.815 | 0.780–0.849 |
| kappa | 0.848 | 0.822–0.872 |
| dice_fractured_mean | 0.781 | 0.769–0.793 |
| dice_detected_mean | 0.804 | 0.796–0.811 |
| garden12_recall | 0.579 | 0.449–0.710 |
| auc_fracture (DeLong) | 0.995 | 0.992–0.999 |
| accuracy_6class (exact) | 923/1043 = 0.885 | 0.864–0.904 |

## N1_segzoom: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.985 | 0.948–1.000 |
| accuracy_6class | 0.848 | 0.794–0.895 |
| macro_f1 | 0.764 | 0.676–0.835 |
| balanced_accuracy | 0.742 | 0.672–0.810 |
| kappa | 0.805 | 0.738–0.865 |
| dice_fractured_mean | 0.743 | 0.719–0.766 |
| dice_detected_mean | 0.754 | 0.733–0.774 |
| garden12_recall | 0.312 | 0.077–0.562 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

## S01_yolov8s_seg_1024: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.975 | 0.967–0.983 |
| fracture_sensitivity | 0.925 | 0.905–0.943 |
| fracture_specificity | 0.970 | 0.951–0.986 |
| accuracy_6class | 0.832 | 0.810–0.854 |
| macro_f1 | 0.744 | 0.707–0.779 |
| balanced_accuracy | 0.738 | 0.698–0.778 |
| kappa | 0.779 | 0.749–0.807 |
| dice_fractured_mean | 0.740 | 0.722–0.755 |
| dice_detected_mean | 0.800 | 0.792–0.807 |
| garden12_recall | 0.509 | 0.379–0.641 |
| auc_fracture (DeLong) | 0.975 | 0.967–0.984 |
| accuracy_6class (exact) | 868/1043 = 0.832 | 0.808–0.854 |

## S01_yolov8s_seg_1024: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.986–0.999 |
| fracture_sensitivity | 0.966 | 0.932–0.993 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.881 | 0.836–0.923 |
| macro_f1 | 0.845 | 0.780–0.898 |
| balanced_accuracy | 0.840 | 0.781–0.894 |
| kappa | 0.849 | 0.792–0.900 |
| dice_fractured_mean | 0.725 | 0.694–0.754 |
| dice_detected_mean | 0.751 | 0.731–0.770 |
| garden12_recall | 0.500 | 0.235–0.750 |
| auc_fracture (DeLong) | 0.994 | 0.988–1.000 |
| accuracy_6class (exact) | 185/210 = 0.881 | 0.829–0.921 |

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

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A1_m0_deletion | 3.15 | OOF (fitted here): 1043 | 0.108 → 0.032 | 0.227 → 0.194 | 0.945 → 0.422 |
| A1_m0_deletion | 3.15 | test ensemble: 210 | 0.089 → 0.067 | 0.224 → 0.198 | 0.638 → 0.403 |
| A1_m0_deletion | 3.15 | test fold models: 5 models | 0.139 → 0.072 (SD 0.014 → 0.018) | 0.275 → 0.228 (SD 0.025 → 0.017) | 1.070 → 0.472 (SD 0.128 → 0.035) |
| N1_segzoom | 3.25 | OOF (fitted here): 1043 | 0.106 → 0.035 | 0.223 → 0.192 | 0.973 → 0.421 |
| N1_segzoom | 3.25 | test ensemble: 210 | 0.112 → 0.061 | 0.225 → 0.196 | 0.662 → 0.394 |
| N1_segzoom | 3.25 | test fold models: 5 models | 0.138 → 0.064 (SD 0.013 → 0.010) | 0.273 → 0.221 (SD 0.025 → 0.017) | 1.035 → 0.448 (SD 0.112 → 0.035) |
| S01_yolov8s_seg_1024 | n/a | OOF (fitted here): 1043 | 0.079 → n/a | 0.323 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test ensemble: 210 | 0.083 → n/a | 0.275 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test fold models: 5 models | 0.082 → n/a (SD 0.007 → n/a) | 0.309 → n/a (SD 0.035 → n/a) | n/a → n/a (SD n/a → n/a) |
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S01_yolov8s_seg_1024: not applicable, 99 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).

## N1_segzoom vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.6073 | 1.0000 |
| accuracy_6class | McNemar | +0.001 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.7539 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.007 | 0.5269 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.005 | 0.4021 | 1.0000 |

## N1_segzoom vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.5567 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.2891 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.5000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.5591 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.000 | 0.5187 | 1.0000 |

## N1_segzoom vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.3441 | 1.0000 |
| accuracy_6class | McNemar | +0.002 | 0.9022 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.007 | 0.6031 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.003 | 0.4291 | 1.0000 |

## N1_segzoom vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2692 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.019 | 0.4071 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.006 | 0.2115 | 1.0000 |

## N1_segzoom vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.053 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.036 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.088 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.041 | 0.0000 | 0.0000 |

## N1_segzoom vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0937 | 0.3747 |
| accuracy_6class | McNemar | -0.033 | 0.2295 | 0.6767 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.4531 | 0.6767 |
| macro_f1 | randomisation (swap per x-ray) | -0.081 | 0.0540 | 0.2699 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.018 | 0.2256 | 0.6767 |

## N1_segzoom vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.6268 | 1.0000 |
| accuracy_6class | McNemar | +0.006 | 0.5614 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.003 | 0.7111 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.015 | 0.2553 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.016 | 0.0000 | 0.0000 |

## N1_segzoom vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7128 | 1.0000 |
| accuracy_6class | McNemar | -0.033 | 0.1671 | 0.6683 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.041 | 0.2671 | 0.8014 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.006 | 0.0159 | 0.0793 |
