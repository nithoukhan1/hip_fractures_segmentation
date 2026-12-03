# Statistics: N2_bgc_full, N2_bgc_train, S10_m0_convnext_unet, A1_m0_deletion, S01_yolov8s_seg_1024, S02_yolov8s_seg_640, S03_yolo11s_seg_1024, S07_unet_r34, S08_deeplabv3p_r34, S09_segformer_b2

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

## S02_yolov8s_seg_640: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.975 | 0.967–0.983 |
| fracture_sensitivity | 0.935 | 0.917–0.953 |
| fracture_specificity | 0.970 | 0.950–0.986 |
| accuracy_6class | 0.826 | 0.802–0.848 |
| macro_f1 | 0.751 | 0.715–0.783 |
| balanced_accuracy | 0.765 | 0.728–0.799 |
| kappa | 0.772 | 0.742–0.799 |
| dice_fractured_mean | 0.746 | 0.730–0.762 |
| dice_detected_mean | 0.798 | 0.791–0.805 |
| garden12_recall | 0.544 | 0.411–0.673 |
| auc_fracture (DeLong) | 0.975 | 0.967–0.984 |
| accuracy_6class (exact) | 862/1043 = 0.826 | 0.802–0.849 |

## S02_yolov8s_seg_640: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.986–0.999 |
| fracture_sensitivity | 0.972 | 0.944–0.993 |
| fracture_specificity | 0.938 | 0.873–0.986 |
| accuracy_6class | 0.838 | 0.783–0.885 |
| macro_f1 | 0.787 | 0.707–0.849 |
| balanced_accuracy | 0.774 | 0.701–0.844 |
| kappa | 0.795 | 0.728–0.852 |
| dice_fractured_mean | 0.731 | 0.699–0.758 |
| dice_detected_mean | 0.752 | 0.731–0.771 |
| garden12_recall | 0.562 | 0.308–0.818 |
| auc_fracture (DeLong) | 0.994 | 0.988–1.000 |
| accuracy_6class (exact) | 176/210 = 0.838 | 0.781–0.885 |

## S03_yolo11s_seg_1024: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.974 | 0.963–0.983 |
| fracture_sensitivity | 0.928 | 0.909–0.947 |
| fracture_specificity | 0.956 | 0.932–0.975 |
| accuracy_6class | 0.822 | 0.798–0.844 |
| macro_f1 | 0.719 | 0.678–0.754 |
| balanced_accuracy | 0.717 | 0.679–0.754 |
| kappa | 0.765 | 0.735–0.793 |
| dice_fractured_mean | 0.743 | 0.726–0.759 |
| dice_detected_mean | 0.800 | 0.793–0.808 |
| garden12_recall | 0.386 | 0.267–0.517 |
| auc_fracture (DeLong) | 0.974 | 0.964–0.983 |
| accuracy_6class (exact) | 857/1043 = 0.822 | 0.797–0.844 |

## S03_yolo11s_seg_1024: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.994 | 0.985–1.000 |
| fracture_sensitivity | 0.972 | 0.945–0.993 |
| fracture_specificity | 0.969 | 0.921–1.000 |
| accuracy_6class | 0.852 | 0.803–0.899 |
| macro_f1 | 0.801 | 0.729–0.860 |
| balanced_accuracy | 0.801 | 0.734–0.863 |
| kappa | 0.813 | 0.752–0.871 |
| dice_fractured_mean | 0.730 | 0.699–0.756 |
| dice_detected_mean | 0.750 | 0.730–0.770 |
| garden12_recall | 0.438 | 0.182–0.692 |
| auc_fracture (DeLong) | 0.994 | 0.987–1.000 |
| accuracy_6class (exact) | 179/210 = 0.852 | 0.797–0.897 |

## S07_unet_r34: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.990 | 0.984–0.994 |
| fracture_sensitivity | 0.969 | 0.956–0.982 |
| fracture_specificity | 0.970 | 0.951–0.986 |
| accuracy_6class | 0.863 | 0.841–0.883 |
| macro_f1 | 0.800 | 0.766–0.832 |
| balanced_accuracy | 0.802 | 0.765–0.836 |
| kappa | 0.820 | 0.792–0.846 |
| dice_fractured_mean | 0.748 | 0.734–0.762 |
| dice_detected_mean | 0.772 | 0.761–0.782 |
| garden12_recall | 0.614 | 0.485–0.739 |
| auc_fracture (DeLong) | 0.990 | 0.984–0.995 |
| accuracy_6class (exact) | 900/1043 = 0.863 | 0.841–0.883 |

## S07_unet_r34: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.966 | 0.932–0.993 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.816–0.908 |
| macro_f1 | 0.799 | 0.714–0.863 |
| balanced_accuracy | 0.771 | 0.699–0.838 |
| kappa | 0.829 | 0.765–0.882 |
| dice_fractured_mean | 0.711 | 0.678–0.740 |
| dice_detected_mean | 0.736 | 0.712–0.757 |
| garden12_recall | 0.375 | 0.133–0.625 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## S08_deeplabv3p_r34: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.990 | 0.985–0.994 |
| fracture_sensitivity | 0.959 | 0.943–0.972 |
| fracture_specificity | 0.964 | 0.942–0.983 |
| accuracy_6class | 0.862 | 0.840–0.882 |
| macro_f1 | 0.800 | 0.765–0.830 |
| balanced_accuracy | 0.798 | 0.764–0.831 |
| kappa | 0.818 | 0.790–0.845 |
| dice_fractured_mean | 0.749 | 0.734–0.763 |
| dice_detected_mean | 0.781 | 0.772–0.791 |
| garden12_recall | 0.596 | 0.469–0.721 |
| auc_fracture (DeLong) | 0.990 | 0.985–0.995 |
| accuracy_6class (exact) | 899/1043 = 0.862 | 0.840–0.882 |

## S08_deeplabv3p_r34: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.931 | 0.889–0.972 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.862 | 0.812–0.907 |
| macro_f1 | 0.778 | 0.696–0.847 |
| balanced_accuracy | 0.753 | 0.688–0.820 |
| kappa | 0.822 | 0.760–0.878 |
| dice_fractured_mean | 0.698 | 0.661–0.734 |
| dice_detected_mean | 0.750 | 0.729–0.771 |
| garden12_recall | 0.250 | 0.056–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 181/210 = 0.862 | 0.808–0.906 |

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
| N2_bgc_full | 2.82 | OOF (fitted here): 1043 | 0.103 → 0.029 | 0.219 → 0.190 | 0.827 → 0.413 |
| N2_bgc_full | 2.82 | test ensemble: 210 | 0.102 → 0.058 | 0.229 → 0.198 | 0.579 → 0.394 |
| N2_bgc_full | 2.82 | test fold models: 5 models | 0.138 → 0.073 (SD 0.018 → 0.029) | 0.278 → 0.228 (SD 0.030 → 0.021) | 0.947 → 0.465 (SD 0.102 → 0.038) |
| N2_bgc_train | 3.01 | OOF (fitted here): 1043 | 0.120 → 0.034 | 0.243 → 0.206 | 0.940 → 0.437 |
| N2_bgc_train | 3.01 | test ensemble: 210 | 0.087 → 0.070 | 0.214 → 0.193 | 0.604 → 0.393 |
| N2_bgc_train | 3.01 | test fold models: 5 models | 0.132 → 0.060 (SD 0.014 → 0.011) | 0.262 → 0.218 (SD 0.029 → 0.020) | 0.944 → 0.449 (SD 0.090 → 0.035) |
| S10_m0_convnext_unet | 3.14 | OOF (fitted here): 1043 | 0.108 → 0.040 | 0.224 → 0.194 | 0.941 → 0.424 |
| S10_m0_convnext_unet | 3.14 | test ensemble: 210 | 0.103 → 0.064 | 0.223 → 0.198 | 0.644 → 0.397 |
| S10_m0_convnext_unet | 3.14 | test fold models: 5 models | 0.131 → 0.062 (SD 0.010 → 0.019) | 0.266 → 0.225 (SD 0.011 → 0.011) | 1.047 → 0.465 (SD 0.085 → 0.021) |
| A1_m0_deletion | 3.15 | OOF (fitted here): 1043 | 0.108 → 0.032 | 0.227 → 0.194 | 0.945 → 0.422 |
| A1_m0_deletion | 3.15 | test ensemble: 210 | 0.089 → 0.067 | 0.224 → 0.198 | 0.638 → 0.403 |
| A1_m0_deletion | 3.15 | test fold models: 5 models | 0.139 → 0.072 (SD 0.014 → 0.018) | 0.275 → 0.228 (SD 0.025 → 0.017) | 1.070 → 0.472 (SD 0.128 → 0.035) |
| S01_yolov8s_seg_1024 | n/a | OOF (fitted here): 1043 | 0.079 → n/a | 0.323 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test ensemble: 210 | 0.083 → n/a | 0.275 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test fold models: 5 models | 0.082 → n/a (SD 0.007 → n/a) | 0.309 → n/a (SD 0.035 → n/a) | n/a → n/a (SD n/a → n/a) |
| S02_yolov8s_seg_640 | n/a | OOF (fitted here): 1043 | 0.082 → n/a | 0.329 → n/a | n/a → n/a |
| S02_yolov8s_seg_640 | n/a | test ensemble: 210 | 0.067 → n/a | 0.317 → n/a | n/a → n/a |
| S02_yolov8s_seg_640 | n/a | test fold models: 5 models | 0.101 → n/a (SD 0.012 → n/a) | 0.357 → n/a (SD 0.029 → n/a) | n/a → n/a (SD n/a → n/a) |
| S03_yolo11s_seg_1024 | n/a | OOF (fitted here): 1043 | 0.073 → n/a | 0.334 → n/a | n/a → n/a |
| S03_yolo11s_seg_1024 | n/a | test ensemble: 210 | 0.100 → n/a | 0.305 → n/a | 0.653 → n/a |
| S03_yolo11s_seg_1024 | n/a | test fold models: 5 models | 0.074 → n/a (SD 0.022 → n/a) | 0.344 → n/a (SD 0.036 → n/a) | n/a → n/a (SD n/a → n/a) |
| S07_unet_r34 | 2.22 | OOF (fitted here): 1043 | 0.115 → 0.035 | 0.258 → 0.240 | 0.927 → 0.573 |
| S07_unet_r34 | 2.22 | test ensemble: 210 | 0.083 → 0.099 | 0.206 → 0.220 | 0.558 → 0.485 |
| S07_unet_r34 | 2.22 | test fold models: 5 models | 0.140 → 0.062 (SD 0.017 → 0.025) | 0.280 → 0.252 (SD 0.028 → 0.021) | 0.931 → 0.576 (SD 0.083 → 0.037) |
| S08_deeplabv3p_r34 | 2.36 | OOF (fitted here): 1043 | 0.115 → 0.031 | 0.250 → 0.223 | 0.863 → 0.509 |
| S08_deeplabv3p_r34 | 2.36 | test ensemble: 210 | 0.075 → 0.098 | 0.194 → 0.209 | 0.525 → 0.444 |
| S08_deeplabv3p_r34 | 2.36 | test fold models: 5 models | 0.124 → 0.055 (SD 0.016 → 0.024) | 0.267 → 0.239 (SD 0.031 → 0.022) | 0.909 → 0.532 (SD 0.072 → 0.037) |
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S01_yolov8s_seg_1024: not applicable, 99 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S02_yolov8s_seg_640: not applicable, 81 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S03_yolo11s_seg_1024: not applicable, 73 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).

## N2_bgc_full vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2747 | 1.0000 |
| accuracy_6class | McNemar | +0.001 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.004 | 0.3877 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.007 | 0.5923 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.005 | 0.0438 | 0.2189 |

## N2_bgc_full vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7467 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.5488 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.6250 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.011 | 0.6363 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.015 | 0.0845 | 0.4226 |

## N2_bgc_full vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.0847 | 0.3389 |
| accuracy_6class | McNemar | +0.002 | 0.8939 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.006 | 0.2379 | 0.7137 |
| macro_f1 | randomisation (swap per x-ray) | +0.007 | 0.5803 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.003 | 0.0452 | 0.2258 |

## N2_bgc_full vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2829 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.5141 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.009 | 0.7507 | 1.0000 |

## N2_bgc_full vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.053 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.042 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.088 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.042 | 0.0000 | 0.0000 |

## N2_bgc_full vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0905 | 0.3979 |
| accuracy_6class | McNemar | -0.029 | 0.3075 | 0.9224 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.4531 | 0.9224 |
| macro_f1 | randomisation (swap per x-ray) | -0.077 | 0.0796 | 0.3979 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.003 | 0.9906 | 0.9906 |

## N2_bgc_full vs S02_yolov8s_seg_640: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.058 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.035 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.081 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.035 | 0.0000 | 0.0000 |

## N2_bgc_full vs S02_yolov8s_seg_640: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0673 | 0.3366 |
| accuracy_6class | McNemar | +0.014 | 0.6636 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.024 | 0.1250 | 0.5000 |
| macro_f1 | randomisation (swap per x-ray) | -0.020 | 0.6473 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.002 | 0.8590 | 1.0000 |

## N2_bgc_full vs S03_yolo11s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.022 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.063 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.045 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.114 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.039 | 0.0000 | 0.0000 |

## N2_bgc_full vs S03_yolo11s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.1191 | 0.5957 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.4531 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.033 | 0.3987 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.5591 | 1.0000 |

## N2_bgc_full vs S07_unet_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0139 | 0.0237 |
| accuracy_6class | McNemar | +0.022 | 0.0059 | 0.0237 |
| fracture_detection | McNemar (binary fracture decision) | +0.013 | 0.0066 | 0.0237 |
| macro_f1 | randomisation (swap per x-ray) | +0.033 | 0.0084 | 0.0237 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.034 | 0.0000 | 0.0000 |

## N2_bgc_full vs S07_unet_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.5501 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6476 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7266 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.031 | 0.3823 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.018 | 0.0012 | 0.0061 |

## N2_bgc_full vs S08_deeplabv3p_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0099 | 0.0296 |
| accuracy_6class | McNemar | +0.023 | 0.0106 | 0.0296 |
| fracture_detection | McNemar (binary fracture decision) | +0.022 | 0.0001 | 0.0005 |
| macro_f1 | randomisation (swap per x-ray) | +0.033 | 0.0258 | 0.0296 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.032 | 0.0000 | 0.0000 |

## N2_bgc_full vs S08_deeplabv3p_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7901 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8318 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.033 | 0.0923 | 0.3691 |
| macro_f1 | randomisation (swap per x-ray) | -0.011 | 0.7826 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.030 | 0.0140 | 0.0698 |

## N2_bgc_full vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.3198 | 0.8350 |
| accuracy_6class | McNemar | +0.006 | 0.5560 | 0.8350 |
| fracture_detection | McNemar (binary fracture decision) | +0.009 | 0.1078 | 0.4310 |
| macro_f1 | randomisation (swap per x-ray) | +0.015 | 0.2783 | 0.8350 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.016 | 0.0000 | 0.0000 |

## N2_bgc_full vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.6705 | 1.0000 |
| accuracy_6class | McNemar | -0.029 | 0.2379 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.037 | 0.3209 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.009 | 0.5778 | 1.0000 |

## N2_bgc_train vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.5113 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 0.5901 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.005 | 0.7273 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.000 | 0.9609 | 1.0000 |

## N2_bgc_train vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5224 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.008 | 0.8010 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.5419 | 1.0000 |

## N2_bgc_train vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7777 | 1.0000 |
| accuracy_6class | McNemar | -0.004 | 0.6940 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.002 | 0.8145 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.005 | 0.7389 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.002 | 0.8368 | 1.0000 |

## N2_bgc_train vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.014 | 0.4531 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.6250 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.004 | 0.8452 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.008 | 0.0088 | 0.0441 |

## N2_bgc_train vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.019 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.047 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.038 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.076 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.037 | 0.0000 | 0.0000 |

## N2_bgc_train vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0673 | 0.3364 |
| accuracy_6class | McNemar | -0.014 | 0.6776 | 0.6776 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.2891 | 0.5781 |
| macro_f1 | randomisation (swap per x-ray) | -0.058 | 0.1422 | 0.4265 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.020 | 0.0766 | 0.3364 |

## N2_bgc_train vs S02_yolov8s_seg_640: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.018 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.053 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.032 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.070 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.030 | 0.0000 | 0.0000 |

## N2_bgc_train vs S02_yolov8s_seg_640: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0564 | 0.2818 |
| accuracy_6class | McNemar | +0.029 | 0.2863 | 0.6259 |
| fracture_detection | McNemar (binary fracture decision) | +0.029 | 0.1094 | 0.4375 |
| macro_f1 | randomisation (swap per x-ray) | -0.001 | 0.9916 | 0.9916 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.015 | 0.2086 | 0.6259 |

## N2_bgc_train vs S03_yolo11s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0001 |
| accuracy_6class | McNemar | +0.058 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.041 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.102 | 0.0002 | 0.0002 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.034 | 0.0000 | 0.0000 |

## N2_bgc_train vs S03_yolo11s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0939 | 0.3755 |
| accuracy_6class | McNemar | +0.014 | 0.6476 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.2891 | 0.8672 |
| macro_f1 | randomisation (swap per x-ray) | -0.014 | 0.6991 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.016 | 0.0616 | 0.3080 |

## N2_bgc_train vs S07_unet_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0920 | 0.2099 |
| accuracy_6class | McNemar | +0.016 | 0.0533 | 0.2099 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.0525 | 0.2099 |
| macro_f1 | randomisation (swap per x-ray) | +0.021 | 0.1248 | 0.2099 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.029 | 0.0000 | 0.0000 |

## N2_bgc_train vs S07_unet_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.2587 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.3750 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.012 | 0.6409 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.035 | 0.0000 | 0.0000 |

## N2_bgc_train vs S08_deeplabv3p_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0850 | 0.1701 |
| accuracy_6class | McNemar | +0.017 | 0.0505 | 0.1514 |
| fracture_detection | McNemar (binary fracture decision) | +0.018 | 0.0019 | 0.0075 |
| macro_f1 | randomisation (swap per x-ray) | +0.021 | 0.1492 | 0.1701 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.027 | 0.0000 | 0.0000 |

## N2_bgc_train vs S08_deeplabv3p_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5962 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.038 | 0.0215 | 0.0859 |
| macro_f1 | randomisation (swap per x-ray) | +0.008 | 0.7584 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.047 | 0.0001 | 0.0005 |

## N2_bgc_train vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.8889 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 0.4049 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.003 | 0.8228 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.011 | 0.0003 | 0.0013 |

## N2_bgc_train vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.3505 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6291 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.018 | 0.6107 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.008 | 0.0092 | 0.0459 |

## N2_bgc_full vs N2_bgc_train: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.002 | 0.2092 | 0.8368 |
| accuracy_6class | McNemar | +0.006 | 0.4966 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.004 | 0.3438 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.012 | 0.3427 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.005 | 0.0768 | 0.3838 |

## N2_bgc_full vs N2_bgc_train: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.2059 | 0.8236 |
| accuracy_6class | McNemar | -0.014 | 0.4531 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.019 | 0.4069 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.017 | 0.0003 | 0.0013 |
