# Statistics: A3_geometry_s3026, S01_yolov8s_seg_1024, S02_yolov8s_seg_640, S03_yolo11s_seg_1024, S04_densenet121, S05_efficientnet_b4, S06_convnext_tiny, S07_unet_r34, S08_deeplabv3p_r34, S09_segformer_b2_s3026, S10_m0_convnext_unet_s3026

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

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

## S10_m0_convnext_unet_s3026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.998 |
| fracture_sensitivity | 0.966 | 0.953–0.979 |
| fracture_specificity | 0.994 | 0.985–1.000 |
| accuracy_6class | 0.880 | 0.859–0.898 |
| macro_f1 | 0.822 | 0.786–0.853 |
| balanced_accuracy | 0.800 | 0.762–0.836 |
| kappa | 0.842 | 0.815–0.865 |
| dice_fractured_mean | 0.777 | 0.764–0.791 |
| dice_detected_mean | 0.805 | 0.797–0.813 |
| garden12_recall | 0.596 | 0.470–0.725 |
| auc_fracture (DeLong) | 0.995 | 0.992–0.998 |
| accuracy_6class (exact) | 918/1043 = 0.880 | 0.859–0.899 |

## S10_m0_convnext_unet_s3026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.998 | 0.995–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.954 | 0.897–1.000 |
| accuracy_6class | 0.857 | 0.804–0.905 |
| macro_f1 | 0.770 | 0.693–0.837 |
| balanced_accuracy | 0.762 | 0.699–0.824 |
| kappa | 0.818 | 0.752–0.878 |
| dice_fractured_mean | 0.741 | 0.716–0.763 |
| dice_detected_mean | 0.751 | 0.731–0.771 |
| garden12_recall | 0.188 | 0.000–0.417 |
| auc_fracture (DeLong) | 0.998 | 0.996–1.000 |
| accuracy_6class (exact) | 180/210 = 0.857 | 0.802–0.901 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_geometry_s3026 | 2.73 | OOF (fitted here): 1043 | 0.107 → 0.037 | 0.231 → 0.193 | 0.837 → 0.428 |
| A3_geometry_s3026 | 2.73 | test ensemble: 210 | 0.078 → 0.056 | 0.204 → 0.185 | 0.530 → 0.376 |
| A3_geometry_s3026 | 2.73 | test fold models: 5 models | 0.124 → 0.066 (SD 0.008 → 0.009) | 0.248 → 0.206 (SD 0.017 → 0.008) | 0.826 → 0.428 (SD 0.047 → 0.016) |
| S01_yolov8s_seg_1024 | n/a | OOF (fitted here): 1043 | 0.079 → n/a | 0.323 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test ensemble: 210 | 0.083 → n/a | 0.275 → n/a | n/a → n/a |
| S01_yolov8s_seg_1024 | n/a | test fold models: 5 models | 0.082 → n/a (SD 0.007 → n/a) | 0.309 → n/a (SD 0.035 → n/a) | n/a → n/a (SD n/a → n/a) |
| S02_yolov8s_seg_640 | n/a | OOF (fitted here): 1043 | 0.082 → n/a | 0.329 → n/a | n/a → n/a |
| S02_yolov8s_seg_640 | n/a | test ensemble: 210 | 0.067 → n/a | 0.317 → n/a | n/a → n/a |
| S02_yolov8s_seg_640 | n/a | test fold models: 5 models | 0.101 → n/a (SD 0.012 → n/a) | 0.357 → n/a (SD 0.029 → n/a) | n/a → n/a (SD n/a → n/a) |
| S03_yolo11s_seg_1024 | n/a | OOF (fitted here): 1043 | 0.073 → n/a | 0.334 → n/a | n/a → n/a |
| S03_yolo11s_seg_1024 | n/a | test ensemble: 210 | 0.100 → n/a | 0.305 → n/a | 0.653 → n/a |
| S03_yolo11s_seg_1024 | n/a | test fold models: 5 models | 0.074 → n/a (SD 0.022 → n/a) | 0.344 → n/a (SD 0.036 → n/a) | n/a → n/a (SD n/a → n/a) |
| S04_densenet121 | 2.44 | OOF (fitted here): 1043 | 0.116 → 0.026 | 0.244 → 0.214 | 0.809 → 0.466 |
| S04_densenet121 | 2.44 | test ensemble: 210 | 0.083 → 0.055 | 0.214 → 0.199 | 0.504 → 0.405 |
| S04_densenet121 | 2.44 | test fold models: 5 models | 0.137 → 0.065 (SD 0.016 → 0.012) | 0.271 → 0.231 (SD 0.035 → 0.025) | 0.852 → 0.484 (SD 0.132 → 0.045) |
| S05_efficientnet_b4 | 3.27 | OOF (fitted here): 1043 | 0.122 → 0.025 | 0.266 → 0.226 | 0.976 → 0.472 |
| S05_efficientnet_b4 | 3.27 | test ensemble: 210 | 0.104 → 0.064 | 0.276 → 0.254 | 0.674 → 0.493 |
| S05_efficientnet_b4 | 3.27 | test fold models: 5 models | 0.166 → 0.066 (SD 0.014 → 0.005) | 0.343 → 0.277 (SD 0.024 → 0.014) | 1.171 → 0.544 (SD 0.209 → 0.048) |
| S06_convnext_tiny | 3.43 | OOF (fitted here): 1043 | 0.127 → 0.046 | 0.259 → 0.215 | 1.130 → 0.459 |
| S06_convnext_tiny | 3.43 | test ensemble: 210 | 0.102 → 0.066 | 0.239 → 0.214 | 0.730 → 0.436 |
| S06_convnext_tiny | 3.43 | test fold models: 5 models | 0.156 → 0.066 (SD 0.014 → 0.013) | 0.311 → 0.252 (SD 0.031 → 0.019) | 1.323 → 0.522 (SD 0.089 → 0.024) |
| S07_unet_r34 | 2.22 | OOF (fitted here): 1043 | 0.115 → 0.035 | 0.258 → 0.240 | 0.927 → 0.573 |
| S07_unet_r34 | 2.22 | test ensemble: 210 | 0.083 → 0.099 | 0.206 → 0.220 | 0.558 → 0.485 |
| S07_unet_r34 | 2.22 | test fold models: 5 models | 0.140 → 0.062 (SD 0.017 → 0.025) | 0.280 → 0.252 (SD 0.028 → 0.021) | 0.931 → 0.576 (SD 0.083 → 0.037) |
| S08_deeplabv3p_r34 | 2.36 | OOF (fitted here): 1043 | 0.115 → 0.031 | 0.250 → 0.223 | 0.863 → 0.509 |
| S08_deeplabv3p_r34 | 2.36 | test ensemble: 210 | 0.075 → 0.098 | 0.194 → 0.209 | 0.525 → 0.444 |
| S08_deeplabv3p_r34 | 2.36 | test fold models: 5 models | 0.124 → 0.055 (SD 0.016 → 0.024) | 0.267 → 0.239 (SD 0.031 → 0.022) | 0.909 → 0.532 (SD 0.072 → 0.037) |
| S09_segformer_b2_s3026 | 2.53 | OOF (fitted here): 1043 | 0.114 → 0.066 | 0.245 → 0.222 | 0.908 → 0.503 |
| S09_segformer_b2_s3026 | 2.53 | test ensemble: 210 | 0.080 → 0.100 | 0.206 → 0.219 | 0.580 → 0.458 |
| S09_segformer_b2_s3026 | 2.53 | test fold models: 5 models | 0.134 → 0.076 (SD 0.016 → 0.008) | 0.273 → 0.245 (SD 0.031 → 0.024) | 0.972 → 0.533 (SD 0.152 → 0.055) |
| S10_m0_convnext_unet_s3026 | 3.21 | OOF (fitted here): 1043 | 0.110 → 0.037 | 0.226 → 0.194 | 0.969 → 0.424 |
| S10_m0_convnext_unet_s3026 | 3.21 | test ensemble: 210 | 0.086 → 0.060 | 0.223 → 0.205 | 0.676 → 0.413 |
| S10_m0_convnext_unet_s3026 | 3.21 | test fold models: 5 models | 0.139 → 0.079 (SD 0.008 → 0.011) | 0.281 → 0.233 (SD 0.015 → 0.014) | 1.116 → 0.478 (SD 0.110 → 0.031) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S01_yolov8s_seg_1024: not applicable, 99 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S02_yolov8s_seg_640: not applicable, 81 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S03_yolo11s_seg_1024: not applicable, 73 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S05_efficientnet_b4: 1 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.

p (Holm, family): p_holm_family: Holm across the 10 compared pairs, each endpoint and scope separately (an endpoint counts only where it was tested).

## A3_geometry_s3026 vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.021 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.045 | 0.0000 | 0.0001 | 0.0003 |
| fracture_detection | McNemar (binary fracture decision) | +0.039 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.077 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.034 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0860 | 0.2943 | 0.7744 |
| accuracy_6class | McNemar | -0.033 | 0.2478 | 0.4956 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.071 | 0.0736 | 0.2943 | 0.7359 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.016 | 0.0536 | 0.2678 | 0.1071 |

## A3_geometry_s3026 vs S02_yolov8s_seg_640: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.051 | 0.0000 | 0.0000 | 0.0001 |
| fracture_detection | McNemar (binary fracture decision) | +0.033 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.070 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.027 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S02_yolov8s_seg_640: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0580 | 0.2901 | 0.5801 |
| accuracy_6class | McNemar | +0.010 | 0.8388 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7266 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.013 | 0.7245 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.011 | 0.1006 | 0.4022 | 0.1071 |

## A3_geometry_s3026 vs S03_yolo11s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.022 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.056 | 0.0000 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.042 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.102 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.031 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S03_yolo11s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.1151 | 0.4604 | 0.8057 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.027 | 0.4847 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.012 | 0.0276 | 0.1381 | 0.0828 |

## A3_geometry_s3026 vs S04_densenet121: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0321 | 0.1282 | 0.0962 |
| accuracy_6class | McNemar | +0.010 | 0.3019 | 0.3543 | 0.8664 |
| fracture_detection | McNemar (binary fracture decision) | +0.011 | 0.0614 | 0.1843 | 0.2457 |
| macro_f1 | randomisation (swap per x-ray) | +0.019 | 0.1772 | 0.3543 | 0.4849 |

## A3_geometry_s3026 vs S04_densenet121: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.5054 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8318 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.7266 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.014 | 0.7373 | 1.0000 | 1.0000 |

## A3_geometry_s3026 vs S05_efficientnet_b4: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0106 | 0.0108 | 0.0531 |
| accuracy_6class | McNemar | +0.030 | 0.0035 | 0.0106 | 0.0247 |
| fracture_detection | McNemar (binary fracture decision) | +0.018 | 0.0054 | 0.0108 | 0.0324 |
| macro_f1 | randomisation (swap per x-ray) | +0.066 | 0.0002 | 0.0008 | 0.0020 |

## A3_geometry_s3026 vs S05_efficientnet_b4: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0976 | 0.3902 | 0.7805 |
| accuracy_6class | McNemar | +0.038 | 0.2153 | 0.6303 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.029 | 0.2101 | 0.6303 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.030 | 0.4969 | 0.6303 | 1.0000 |

## A3_geometry_s3026 vs S06_convnext_tiny: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0068 | 0.0272 | 0.0476 |
| accuracy_6class | McNemar | +0.013 | 0.1456 | 0.1975 | 0.5825 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.0987 | 0.1975 | 0.2962 |
| macro_f1 | randomisation (swap per x-ray) | +0.038 | 0.0108 | 0.0324 | 0.0648 |

## A3_geometry_s3026 vs S06_convnext_tiny: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3061 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.4531 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.032 | 0.2565 | 1.0000 | 1.0000 |

## A3_geometry_s3026 vs S07_unet_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0218 | 0.0872 | 0.0872 |
| accuracy_6class | McNemar | +0.014 | 0.1053 | 0.1940 | 0.5267 |
| fracture_detection | McNemar (binary fracture decision) | +0.011 | 0.0433 | 0.1299 | 0.2164 |
| macro_f1 | randomisation (swap per x-ray) | +0.021 | 0.0970 | 0.1940 | 0.4849 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.026 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S07_unet_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7249 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.4807 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.025 | 0.4601 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.031 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S08_deeplabv3p_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0076 | 0.0227 | 0.0476 |
| accuracy_6class | McNemar | +0.015 | 0.0805 | 0.1610 | 0.4830 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.0005 | 0.0021 | 0.0037 |
| macro_f1 | randomisation (swap per x-ray) | +0.022 | 0.1132 | 0.1610 | 0.4849 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.025 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s3026 vs S08_deeplabv3p_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.6176 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6476 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.4240 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.004 | 0.9004 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.043 | 0.0001 | 0.0005 | 0.0006 |

## A3_geometry_s3026 vs S09_segformer_b2_s3026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.1774 | 0.5479 | 0.3549 |
| accuracy_6class | McNemar | +0.010 | 0.2888 | 0.5479 | 0.8664 |
| fracture_detection | McNemar (binary fracture decision) | +0.008 | 0.1686 | 0.5479 | 0.3373 |
| macro_f1 | randomisation (swap per x-ray) | +0.019 | 0.1370 | 0.5479 | 0.4849 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.008 | 0.0107 | 0.0533 | 0.0213 |

## A3_geometry_s3026 vs S09_segformer_b2_s3026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5721 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.024 | 0.3833 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7744 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.043 | 0.1838 | 0.7351 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.026 | 0.0001 | 0.0006 | 0.0006 |

## A3_geometry_s3026 vs S10_m0_convnext_unet_s3026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4764 | 1.0000 | 0.4764 |
| accuracy_6class | McNemar | -0.003 | 0.8126 | 1.0000 | 0.8664 |
| fracture_detection | McNemar (binary fracture decision) | +0.004 | 0.5235 | 1.0000 | 0.5235 |
| macro_f1 | randomisation (swap per x-ray) | -0.001 | 0.9556 | 1.0000 | 0.9556 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.004 | 0.0127 | 0.0637 | 0.0213 |

## A3_geometry_s3026 vs S10_m0_convnext_unet_s3026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.4381 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.7905 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.004 | 0.8826 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.0025 | 0.0125 | 0.0100 |
