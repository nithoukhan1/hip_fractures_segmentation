# Statistics: A3_segformer, S09_segformer_plainhead, S09_segformer_b2, A3_geometry, S10_m0_convnext_unet

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## A3_segformer: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.965 | 0.951–0.978 |
| fracture_specificity | 0.989 | 0.977–0.997 |
| accuracy_6class | 0.862 | 0.840–0.883 |
| macro_f1 | 0.791 | 0.755–0.823 |
| balanced_accuracy | 0.775 | 0.738–0.813 |
| kappa | 0.818 | 0.790–0.845 |
| dice_fractured_mean | 0.765 | 0.751–0.778 |
| dice_detected_mean | 0.793 | 0.784–0.802 |
| garden12_recall | 0.526 | 0.393–0.660 |
| auc_fracture (DeLong) | 0.995 | 0.991–0.998 |
| accuracy_6class (exact) | 899/1043 = 0.862 | 0.840–0.882 |

## A3_segformer: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.945 | 0.903–0.979 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.818–0.911 |
| macro_f1 | 0.783 | 0.700–0.850 |
| balanced_accuracy | 0.756 | 0.689–0.824 |
| kappa | 0.828 | 0.766–0.884 |
| dice_fractured_mean | 0.711 | 0.675–0.744 |
| dice_detected_mean | 0.752 | 0.730–0.772 |
| garden12_recall | 0.312 | 0.091–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## S09_segformer_plainhead: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.989–0.997 |
| fracture_sensitivity | 0.968 | 0.954–0.980 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.868 | 0.846–0.887 |
| macro_f1 | 0.805 | 0.770–0.835 |
| balanced_accuracy | 0.797 | 0.760–0.832 |
| kappa | 0.826 | 0.798–0.850 |
| dice_fractured_mean | 0.764 | 0.751–0.778 |
| dice_detected_mean | 0.790 | 0.780–0.799 |
| garden12_recall | 0.579 | 0.451–0.708 |
| auc_fracture (DeLong) | 0.994 | 0.990–0.998 |
| accuracy_6class (exact) | 905/1043 = 0.868 | 0.846–0.888 |

## S09_segformer_plainhead: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.995–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.871 | 0.823–0.914 |
| macro_f1 | 0.790 | 0.707–0.858 |
| balanced_accuracy | 0.773 | 0.705–0.840 |
| kappa | 0.836 | 0.776–0.889 |
| dice_fractured_mean | 0.737 | 0.709–0.761 |
| dice_detected_mean | 0.742 | 0.716–0.764 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.996–1.000 |
| accuracy_6class (exact) | 183/210 = 0.871 | 0.818–0.914 |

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

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_segformer | 2.75 | OOF (fitted here): 1043 | 0.118 → 0.045 | 0.246 → 0.210 | 0.867 → 0.448 |
| A3_segformer | 2.75 | test ensemble: 210 | 0.076 → 0.059 | 0.194 → 0.194 | 0.606 → 0.410 |
| A3_segformer | 2.75 | test fold models: 5 models | 0.119 → 0.069 (SD 0.017 → 0.017) | 0.242 → 0.215 (SD 0.028 → 0.021) | 0.928 → 0.468 (SD 0.113 → 0.045) |
| S09_segformer_plainhead | 2.88 | OOF (fitted here): 1043 | 0.116 → 0.055 | 0.242 → 0.208 | 0.918 → 0.448 |
| S09_segformer_plainhead | 2.88 | test ensemble: 210 | 0.081 → 0.058 | 0.216 → 0.201 | 0.645 → 0.423 |
| S09_segformer_plainhead | 2.88 | test fold models: 5 models | 0.131 → 0.074 (SD 0.024 → 0.022) | 0.271 → 0.227 (SD 0.044 → 0.030) | 1.012 → 0.486 (SD 0.142 → 0.051) |
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3_segformer vs S09_segformer_plainhead: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.7298 | 1.0000 |
| accuracy_6class | McNemar | -0.006 | 0.5386 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.014 | 0.2849 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.9323 | 1.0000 |

## A3_segformer vs S09_segformer_plainhead: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.3467 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0703 | 0.3516 |
| macro_f1 | randomisation (swap per x-ray) | -0.007 | 0.8412 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.026 | 0.5135 | 1.0000 |

## A3_segformer vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.8134 | 1.0000 |
| accuracy_6class | McNemar | -0.017 | 0.0662 | 0.3308 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.026 | 0.0704 | 0.3308 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.2621 | 0.7864 |

## A3_segformer vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2848 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.5488 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0312 | 0.1562 |
| macro_f1 | randomisation (swap per x-ray) | -0.021 | 0.4675 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.026 | 0.2648 | 1.0000 |

## S09_segformer_plainhead vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.9229 | 1.0000 |
| accuracy_6class | McNemar | -0.012 | 0.2299 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.013 | 0.3691 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.3989 | 1.0000 |

## S09_segformer_plainhead vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7904 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.7539 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.5755 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.7462 | 1.0000 |

## A3_segformer vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.5388 | 0.9165 |
| accuracy_6class | McNemar | -0.027 | 0.0015 | 0.0061 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 0.4583 | 0.9165 |
| macro_f1 | randomisation (swap per x-ray) | -0.047 | 0.0004 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0459 | 0.1376 |

## A3_segformer vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2693 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.8145 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.003 | 0.9422 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.023 | 0.0202 | 0.1009 |

## A3_segformer vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.9849 | 0.9849 |
| accuracy_6class | McNemar | -0.022 | 0.0076 | 0.0305 |
| fracture_detection | McNemar (binary fracture decision) | -0.006 | 0.2632 | 0.5264 |
| macro_f1 | randomisation (swap per x-ray) | -0.035 | 0.0058 | 0.0290 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.011 | 0.0151 | 0.0453 |

## A3_segformer vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.033 | 0.0156 | 0.0781 |
| macro_f1 | randomisation (swap per x-ray) | +0.004 | 0.9038 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.033 | 0.0449 | 0.1797 |

## S09_segformer_plainhead vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.7124 | 0.7124 |
| accuracy_6class | McNemar | -0.016 | 0.0396 | 0.1585 |
| fracture_detection | McNemar (binary fracture decision) | -0.006 | 0.2379 | 0.4758 |
| macro_f1 | randomisation (swap per x-ray) | -0.021 | 0.1312 | 0.3935 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0118 | 0.0591 |

## S09_segformer_plainhead vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3718 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.011 | 0.6991 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.2225 | 1.0000 |
