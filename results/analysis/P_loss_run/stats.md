# Statistics: A3_lossmc, S10_lossmc, S10_m0_convnext_unet, A3_geometry

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## A3_lossmc: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.993–0.998 |
| fracture_sensitivity | 0.965 | 0.950–0.978 |
| fracture_specificity | 0.994 | 0.986–1.000 |
| accuracy_6class | 0.887 | 0.867–0.905 |
| macro_f1 | 0.836 | 0.802–0.863 |
| balanced_accuracy | 0.816 | 0.780–0.850 |
| kappa | 0.851 | 0.825–0.874 |
| dice_fractured_mean | 0.770 | 0.757–0.783 |
| dice_detected_mean | 0.798 | 0.790–0.807 |
| garden12_recall | 0.614 | 0.489–0.738 |
| auc_fracture (DeLong) | 0.996 | 0.993–0.998 |
| accuracy_6class (exact) | 925/1043 = 0.887 | 0.866–0.905 |

## A3_lossmc: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.938 | 0.896–0.973 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.862 | 0.816–0.908 |
| macro_f1 | 0.788 | 0.709–0.854 |
| balanced_accuracy | 0.761 | 0.696–0.830 |
| kappa | 0.822 | 0.765–0.880 |
| dice_fractured_mean | 0.715 | 0.677–0.748 |
| dice_detected_mean | 0.762 | 0.743–0.781 |
| garden12_recall | 0.312 | 0.091–0.562 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 181/210 = 0.862 | 0.808–0.906 |

## S10_lossmc: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.990–0.998 |
| fracture_sensitivity | 0.985 | 0.975–0.994 |
| fracture_specificity | 0.981 | 0.965–0.994 |
| accuracy_6class | 0.880 | 0.859–0.898 |
| macro_f1 | 0.825 | 0.791–0.854 |
| balanced_accuracy | 0.821 | 0.784–0.854 |
| kappa | 0.843 | 0.816–0.866 |
| dice_fractured_mean | 0.784 | 0.772–0.795 |
| dice_detected_mean | 0.796 | 0.787–0.805 |
| garden12_recall | 0.684 | 0.556–0.803 |
| auc_fracture (DeLong) | 0.995 | 0.991–0.999 |
| accuracy_6class (exact) | 918/1043 = 0.880 | 0.859–0.899 |

## S10_lossmc: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.862 | 0.810–0.910 |
| macro_f1 | 0.785 | 0.702–0.851 |
| balanced_accuracy | 0.765 | 0.699–0.832 |
| kappa | 0.824 | 0.760–0.883 |
| dice_fractured_mean | 0.741 | 0.716–0.763 |
| dice_detected_mean | 0.751 | 0.731–0.771 |
| garden12_recall | 0.312 | 0.091–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 181/210 = 0.862 | 0.808–0.906 |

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
| A3_lossmc | 2.67 | OOF (fitted here): 1043 | 0.098 → 0.037 | 0.211 → 0.189 | 0.854 → 0.440 |
| A3_lossmc | 2.67 | test ensemble: 210 | 0.067 → 0.079 | 0.188 → 0.180 | 0.499 → 0.379 |
| A3_lossmc | 2.67 | test fold models: 5 models | 0.118 → 0.057 (SD 0.025 → 0.019) | 0.242 → 0.211 (SD 0.046 → 0.032) | 0.869 → 0.454 (SD 0.170 → 0.064) |
| S10_lossmc | 2.98 | OOF (fitted here): 1043 | 0.109 → 0.054 | 0.224 → 0.192 | 0.930 → 0.435 |
| S10_lossmc | 2.98 | test ensemble: 210 | 0.089 → 0.072 | 0.214 → 0.196 | 0.604 → 0.399 |
| S10_lossmc | 2.98 | test fold models: 5 models | 0.134 → 0.070 (SD 0.012 → 0.015) | 0.270 → 0.228 (SD 0.021 → 0.020) | 1.057 → 0.485 (SD 0.143 → 0.041) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3_lossmc vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4672 | 1.0000 |
| accuracy_6class | McNemar | +0.003 | 0.7754 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.004 | 0.4545 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.010 | 0.3959 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.0272 | 0.1360 |

## A3_lossmc vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.038 | 0.0078 | 0.0391 |
| macro_f1 | randomisation (swap per x-ray) | +0.009 | 0.7984 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.029 | 0.9277 | 1.0000 |

## A3_lossmc vs A3_geometry: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.9806 | 1.0000 |
| accuracy_6class | McNemar | -0.002 | 0.8854 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.6476 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.002 | 0.8526 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.6906 | 1.0000 |

## A3_lossmc vs A3_geometry: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2342 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.7905 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.003 | 0.9286 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.019 | 0.7047 | 1.0000 |

## A3_lossmc vs S10_lossmc: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.6460 | 1.0000 |
| accuracy_6class | McNemar | +0.007 | 0.4188 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.009 | 0.1078 | 0.4310 |
| macro_f1 | randomisation (swap per x-ray) | +0.010 | 0.3895 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.014 | 0.0191 | 0.0957 |

## A3_lossmc vs S10_lossmc: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8832 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.029 | 0.0703 | 0.3516 |
| macro_f1 | randomisation (swap per x-ray) | +0.003 | 0.8976 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.026 | 0.5212 | 1.0000 |

## S10_lossmc vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.8018 | 1.0000 |
| accuracy_6class | McNemar | -0.004 | 0.6889 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 0.3018 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.000 | 0.9964 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.007 | 0.4034 | 1.0000 |

## S10_lossmc vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.8880 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.5000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.006 | 0.8808 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.002 | 0.0464 | 0.2321 |
