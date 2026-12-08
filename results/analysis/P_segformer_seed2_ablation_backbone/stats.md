# Statistics: A3_geometry, A3_geometry_s3026, A3_geometry_s4026, A3G_geometry_no_region, S09_segformer_b2, S09_segformer_b2_s3026, S10_m0_convnext_unet, A1_m0_deletion

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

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

## A3_geometry_s3026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.992–0.998 |
| fracture_sensitivity | 0.985 | 0.975–0.993 |
| fracture_specificity | 0.970 | 0.951–0.986 |
| accuracy_6class | 0.877 | 0.857–0.895 |
| macro_f1 | 0.821 | 0.788–0.849 |
| balanced_accuracy | 0.817 | 0.781–0.849 |
| kappa | 0.839 | 0.812–0.862 |
| dice_fractured_mean | 0.774 | 0.762–0.785 |
| dice_detected_mean | 0.785 | 0.775–0.795 |
| garden12_recall | 0.649 | 0.525–0.774 |
| auc_fracture (DeLong) | 0.996 | 0.993–0.999 |
| accuracy_6class (exact) | 915/1043 = 0.877 | 0.856–0.897 |

## A3_geometry_s3026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.923 | 0.847–0.984 |
| accuracy_6class | 0.848 | 0.795–0.895 |
| macro_f1 | 0.774 | 0.693–0.840 |
| balanced_accuracy | 0.757 | 0.687–0.827 |
| kappa | 0.806 | 0.741–0.864 |
| dice_fractured_mean | 0.742 | 0.716–0.766 |
| dice_detected_mean | 0.747 | 0.722–0.770 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 178/210 = 0.848 | 0.792–0.893 |

## A3_geometry_s4026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.993–0.998 |
| fracture_sensitivity | 0.966 | 0.952–0.978 |
| fracture_specificity | 0.992 | 0.980–1.000 |
| accuracy_6class | 0.885 | 0.865–0.903 |
| macro_f1 | 0.827 | 0.793–0.857 |
| balanced_accuracy | 0.803 | 0.766–0.838 |
| kappa | 0.848 | 0.822–0.872 |
| dice_fractured_mean | 0.768 | 0.754–0.781 |
| dice_detected_mean | 0.795 | 0.785–0.804 |
| garden12_recall | 0.579 | 0.446–0.708 |
| auc_fracture (DeLong) | 0.996 | 0.994–0.999 |
| accuracy_6class (exact) | 923/1043 = 0.885 | 0.864–0.904 |

## A3_geometry_s4026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.966 | 0.932–0.993 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.871 | 0.825–0.914 |
| macro_f1 | 0.792 | 0.716–0.855 |
| balanced_accuracy | 0.773 | 0.709–0.836 |
| kappa | 0.835 | 0.776–0.888 |
| dice_fractured_mean | 0.733 | 0.703–0.761 |
| dice_detected_mean | 0.759 | 0.740–0.778 |
| garden12_recall | 0.250 | 0.059–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 183/210 = 0.871 | 0.818–0.914 |

## A3G_geometry_no_region: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.993 | 0.988–0.997 |
| fracture_sensitivity | 0.978 | 0.966–0.988 |
| fracture_specificity | 0.981 | 0.965–0.994 |
| accuracy_6class | 0.874 | 0.853–0.893 |
| macro_f1 | 0.811 | 0.774–0.842 |
| balanced_accuracy | 0.806 | 0.768–0.841 |
| kappa | 0.835 | 0.809–0.860 |
| dice_fractured_mean | 0.779 | 0.766–0.790 |
| dice_detected_mean | 0.796 | 0.787–0.805 |
| garden12_recall | 0.632 | 0.508–0.758 |
| auc_fracture (DeLong) | 0.993 | 0.989–0.998 |
| accuracy_6class (exact) | 912/1043 = 0.874 | 0.853–0.894 |

## A3G_geometry_no_region: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 1.000 | 0.999–1.000 |
| fracture_sensitivity | 0.993 | 0.979–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.871 | 0.826–0.915 |
| macro_f1 | 0.801 | 0.716–0.868 |
| balanced_accuracy | 0.777 | 0.708–0.846 |
| kappa | 0.836 | 0.778–0.892 |
| dice_fractured_mean | 0.740 | 0.715–0.762 |
| dice_detected_mean | 0.745 | 0.722–0.766 |
| garden12_recall | 0.438 | 0.182–0.692 |
| auc_fracture (DeLong) | 1.000 | 0.999–1.000 |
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

## S09_segformer_b2_s3026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.993 | 0.987–0.997 |
| fracture_sensitivity | 0.968 | 0.954–0.980 |
| fracture_specificity | 0.981 | 0.965–0.994 |
| accuracy_6class | 0.868 | 0.847–0.887 |
| macro_f1 | 0.802 | 0.767–0.832 |
| balanced_accuracy | 0.797 | 0.760–0.829 |
| kappa | 0.826 | 0.799–0.852 |
| dice_fractured_mean | 0.766 | 0.753–0.779 |
| dice_detected_mean | 0.792 | 0.783–0.800 |
| garden12_recall | 0.526 | 0.393–0.656 |
| auc_fracture (DeLong) | 0.993 | 0.988–0.997 |
| accuracy_6class (exact) | 905/1043 = 0.868 | 0.846–0.888 |

## S09_segformer_b2_s3026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.945 | 0.903–0.979 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.871 | 0.823–0.915 |
| macro_f1 | 0.817 | 0.736–0.879 |
| balanced_accuracy | 0.789 | 0.717–0.859 |
| kappa | 0.835 | 0.772–0.890 |
| dice_fractured_mean | 0.715 | 0.680–0.749 |
| dice_detected_mean | 0.757 | 0.738–0.776 |
| garden12_recall | 0.438 | 0.182–0.667 |
| auc_fracture (DeLong) | 0.999 | 0.996–1.000 |
| accuracy_6class (exact) | 183/210 = 0.871 | 0.818–0.914 |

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

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_geometry | 2.64 | OOF (fitted here): 1043 | 0.097 → 0.045 | 0.201 → 0.178 | 0.762 → 0.402 |
| A3_geometry | 2.64 | test ensemble: 210 | 0.087 → 0.074 | 0.193 → 0.191 | 0.573 → 0.403 |
| A3_geometry | 2.64 | test fold models: 5 models | 0.120 → 0.064 (SD 0.010 → 0.008) | 0.244 → 0.210 (SD 0.017 → 0.015) | 0.855 → 0.447 (SD 0.114 → 0.035) |
| A3_geometry_s3026 | 2.73 | OOF (fitted here): 1043 | 0.107 → 0.037 | 0.231 → 0.193 | 0.837 → 0.428 |
| A3_geometry_s3026 | 2.73 | test ensemble: 210 | 0.078 → 0.056 | 0.204 → 0.185 | 0.530 → 0.376 |
| A3_geometry_s3026 | 2.73 | test fold models: 5 models | 0.124 → 0.066 (SD 0.008 → 0.009) | 0.248 → 0.206 (SD 0.017 → 0.008) | 0.826 → 0.428 (SD 0.047 → 0.016) |
| A3_geometry_s4026 | 2.72 | OOF (fitted here): 1043 | 0.096 → 0.033 | 0.209 → 0.184 | 0.804 → 0.417 |
| A3_geometry_s4026 | 2.72 | test ensemble: 210 | 0.078 → 0.051 | 0.197 → 0.181 | 0.506 → 0.366 |
| A3_geometry_s4026 | 2.72 | test fold models: 5 models | 0.120 → 0.056 (SD 0.017 → 0.016) | 0.242 → 0.208 (SD 0.026 → 0.021) | 0.864 → 0.439 (SD 0.102 → 0.042) |
| A3G_geometry_no_region | 3.19 | OOF (fitted here): 1043 | 0.109 → 0.043 | 0.231 → 0.199 | 0.969 → 0.432 |
| A3G_geometry_no_region | 3.19 | test ensemble: 210 | 0.091 → 0.060 | 0.229 → 0.200 | 0.614 → 0.394 |
| A3G_geometry_no_region | 3.19 | test fold models: 5 models | 0.138 → 0.062 (SD 0.019 → 0.010) | 0.280 → 0.230 (SD 0.033 → 0.026) | 1.099 → 0.476 (SD 0.200 → 0.061) |
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |
| S09_segformer_b2_s3026 | 2.53 | OOF (fitted here): 1043 | 0.114 → 0.066 | 0.245 → 0.222 | 0.908 → 0.503 |
| S09_segformer_b2_s3026 | 2.53 | test ensemble: 210 | 0.080 → 0.100 | 0.206 → 0.219 | 0.580 → 0.458 |
| S09_segformer_b2_s3026 | 2.53 | test fold models: 5 models | 0.134 → 0.076 (SD 0.016 → 0.008) | 0.273 → 0.245 (SD 0.031 → 0.024) | 0.972 → 0.533 (SD 0.152 → 0.055) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A1_m0_deletion | 3.15 | OOF (fitted here): 1043 | 0.108 → 0.032 | 0.227 → 0.194 | 0.945 → 0.422 |
| A1_m0_deletion | 3.15 | test ensemble: 210 | 0.089 → 0.067 | 0.224 → 0.198 | 0.638 → 0.403 |
| A1_m0_deletion | 3.15 | test fold models: 5 models | 0.139 → 0.072 (SD 0.014 → 0.018) | 0.275 → 0.228 (SD 0.025 → 0.017) | 1.070 → 0.472 (SD 0.128 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3_geometry vs S09_segformer_b2_s3026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.2291 | 0.4581 |
| accuracy_6class | McNemar | +0.021 | 0.0169 | 0.0648 |
| fracture_detection | McNemar (binary fracture decision) | +0.006 | 0.3075 | 0.4581 |
| macro_f1 | randomisation (swap per x-ray) | +0.035 | 0.0162 | 0.0648 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.011 | 0.0024 | 0.0120 |

## A3_geometry vs S09_segformer_b2_s3026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7782 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6776 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.031 | 0.4041 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.018 | 0.0142 | 0.0708 |

## A3_geometry_s3026 vs S09_segformer_b2_s3026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.1774 | 0.5479 |
| accuracy_6class | McNemar | +0.010 | 0.2888 | 0.5479 |
| fracture_detection | McNemar (binary fracture decision) | +0.008 | 0.1686 | 0.5479 |
| macro_f1 | randomisation (swap per x-ray) | +0.019 | 0.1370 | 0.5479 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.008 | 0.0107 | 0.0533 |

## A3_geometry_s3026 vs S09_segformer_b2_s3026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5721 | 1.0000 |
| accuracy_6class | McNemar | -0.024 | 0.3833 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7744 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.043 | 0.1838 | 0.7351 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.026 | 0.0001 | 0.0006 |

## A3_geometry_s4026 vs S09_segformer_b2_s3026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0746 | 0.2238 |
| accuracy_6class | McNemar | +0.017 | 0.0414 | 0.2070 |
| fracture_detection | McNemar (binary fracture decision) | +0.003 | 0.6776 | 0.6776 |
| macro_f1 | randomisation (swap per x-ray) | +0.024 | 0.0892 | 0.2238 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.0549 | 0.2195 |

## A3_geometry_s4026 vs S09_segformer_b2_s3026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.5186 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.3750 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.025 | 0.4495 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.017 | 0.0202 | 0.1011 |

## A3_geometry vs A3G_geometry_no_region: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.1019 | 0.4077 |
| accuracy_6class | McNemar | +0.014 | 0.1053 | 0.4077 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.027 | 0.0714 | 0.3569 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.002 | 0.2582 | 0.5164 |

## A3_geometry vs A3G_geometry_no_region: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4175 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6291 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.024 | 0.1797 | 0.8144 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.5857 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.1629 | 0.8144 |

## A3G_geometry_no_region vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3073 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.2451 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.2913 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.8501 | 1.0000 |

## A3G_geometry_no_region vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7525 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.022 | 0.2943 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.1907 | 0.9533 |

## A3_geometry_s3026 vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.1558 | 0.6382 |
| accuracy_6class | McNemar | -0.006 | 0.5386 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.003 | 0.6636 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.004 | 0.7760 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.1276 | 0.6382 |

## A3_geometry_s3026 vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2329 | 0.9317 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.6875 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.009 | 0.7970 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.004 | 0.0107 | 0.0535 |

## A3_geometry_s4026 vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.0476 | 0.1904 |
| accuracy_6class | McNemar | +0.002 | 0.8899 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.8145 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.002 | 0.9138 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.0094 | 0.0470 |

## A3_geometry_s4026 vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2523 | 1.0000 |
| accuracy_6class | McNemar | +0.019 | 0.3877 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.009 | 0.7554 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.005 | 0.3650 | 1.0000 |

## A3_geometry vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2172 | 1.0000 |
| accuracy_6class | McNemar | +0.006 | 0.5258 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.001 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.012 | 0.3783 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.2984 | 1.0000 |

## A3_geometry vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2319 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.4531 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.003 | 0.9148 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.4568 | 1.0000 |
