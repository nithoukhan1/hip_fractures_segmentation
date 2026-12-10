# Statistics: A3_geometry_s4026, S01_yolov8s_seg_1024, S02_yolov8s_seg_640, S03_yolo11s_seg_1024, S04_densenet121, S05_efficientnet_b4, S06_convnext_tiny, S07_unet_r34, S08_deeplabv3p_r34, S09_segformer_b2_s4026, S10_m0_convnext_unet_s4026

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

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

## S09_segformer_b2_s4026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.992 | 0.986–0.996 |
| fracture_sensitivity | 0.972 | 0.960–0.984 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.877 | 0.858–0.896 |
| macro_f1 | 0.816 | 0.782–0.845 |
| balanced_accuracy | 0.809 | 0.774–0.843 |
| kappa | 0.839 | 0.814–0.863 |
| dice_fractured_mean | 0.769 | 0.756–0.781 |
| dice_detected_mean | 0.791 | 0.782–0.799 |
| garden12_recall | 0.614 | 0.482–0.745 |
| auc_fracture (DeLong) | 0.992 | 0.986–0.997 |
| accuracy_6class (exact) | 915/1043 = 0.877 | 0.856–0.897 |

## S09_segformer_b2_s4026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.987–1.000 |
| fracture_sensitivity | 0.938 | 0.897–0.973 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.843 | 0.791–0.889 |
| macro_f1 | 0.759 | 0.672–0.827 |
| balanced_accuracy | 0.734 | 0.665–0.806 |
| kappa | 0.798 | 0.733–0.856 |
| dice_fractured_mean | 0.708 | 0.672–0.740 |
| dice_detected_mean | 0.755 | 0.735–0.774 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.996 | 0.988–1.000 |
| accuracy_6class (exact) | 177/210 = 0.843 | 0.786–0.889 |

## S10_m0_convnext_unet_s4026: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.997 | 0.994–0.999 |
| fracture_sensitivity | 0.975 | 0.962–0.985 |
| fracture_specificity | 0.983 | 0.969–0.995 |
| accuracy_6class | 0.881 | 0.861–0.900 |
| macro_f1 | 0.820 | 0.786–0.850 |
| balanced_accuracy | 0.809 | 0.772–0.844 |
| kappa | 0.844 | 0.818–0.869 |
| dice_fractured_mean | 0.780 | 0.768–0.792 |
| dice_detected_mean | 0.800 | 0.792–0.808 |
| garden12_recall | 0.614 | 0.481–0.741 |
| auc_fracture (DeLong) | 0.997 | 0.994–0.999 |
| accuracy_6class (exact) | 919/1043 = 0.881 | 0.860–0.900 |

## S10_m0_convnext_unet_s4026: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.986 | 0.966–1.000 |
| fracture_specificity | 0.969 | 0.918–1.000 |
| accuracy_6class | 0.867 | 0.817–0.910 |
| macro_f1 | 0.789 | 0.704–0.856 |
| balanced_accuracy | 0.767 | 0.697–0.834 |
| kappa | 0.830 | 0.767–0.884 |
| dice_fractured_mean | 0.740 | 0.714–0.764 |
| dice_detected_mean | 0.751 | 0.728–0.771 |
| garden12_recall | 0.375 | 0.133–0.625 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_geometry_s4026 | 2.72 | OOF (fitted here): 1043 | 0.096 → 0.033 | 0.209 → 0.184 | 0.804 → 0.417 |
| A3_geometry_s4026 | 2.72 | test ensemble: 210 | 0.078 → 0.051 | 0.197 → 0.181 | 0.506 → 0.366 |
| A3_geometry_s4026 | 2.72 | test fold models: 5 models | 0.120 → 0.056 (SD 0.017 → 0.016) | 0.242 → 0.208 (SD 0.026 → 0.021) | 0.864 → 0.439 (SD 0.102 → 0.042) |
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
| S09_segformer_b2_s4026 | 2.43 | OOF (fitted here): 1043 | 0.104 → 0.031 | 0.231 → 0.213 | 0.839 → 0.484 |
| S09_segformer_b2_s4026 | 2.43 | test ensemble: 210 | 0.102 → 0.064 | 0.216 → 0.213 | 0.579 → 0.440 |
| S09_segformer_b2_s4026 | 2.43 | test fold models: 5 models | 0.123 → 0.058 (SD 0.008 → 0.013) | 0.260 → 0.235 (SD 0.014 → 0.011) | 0.889 → 0.504 (SD 0.067 → 0.025) |
| S10_m0_convnext_unet_s4026 | 3.11 | OOF (fitted here): 1043 | 0.107 → 0.044 | 0.222 → 0.189 | 0.905 → 0.409 |
| S10_m0_convnext_unet_s4026 | 3.11 | test ensemble: 210 | 0.081 → 0.062 | 0.214 → 0.196 | 0.601 → 0.388 |
| S10_m0_convnext_unet_s4026 | 3.11 | test fold models: 5 models | 0.137 → 0.066 (SD 0.014 → 0.014) | 0.273 → 0.223 (SD 0.030 → 0.025) | 1.010 → 0.452 (SD 0.120 → 0.039) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S01_yolov8s_seg_1024: not applicable, 99 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S02_yolov8s_seg_640: not applicable, 81 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S03_yolo11s_seg_1024: not applicable, 73 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S05_efficientnet_b4: 1 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.

p (Holm, family): p_holm_family: Holm across the 10 compared pairs, each endpoint and scope separately (an endpoint counts only where it was tested).

## A3_geometry_s4026 vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.021 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.053 | 0.0000 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.035 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.082 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.028 | 0.0000 | 0.0001 | 0.0002 |

## A3_geometry_s4026 vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0763 | 0.3814 | 0.6865 |
| accuracy_6class | McNemar | -0.010 | 0.8450 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.053 | 0.2032 | 0.8126 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.008 | 0.2387 | 0.8126 | 0.7160 |

## A3_geometry_s4026 vs S02_yolov8s_seg_640: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.021 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.058 | 0.0000 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.028 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.076 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.022 | 0.0001 | 0.0001 | 0.0002 |

## A3_geometry_s4026 vs S02_yolov8s_seg_640: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0544 | 0.2720 | 0.5441 |
| accuracy_6class | McNemar | +0.033 | 0.2295 | 0.9181 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.5078 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.005 | 0.8980 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.4959 | 1.0000 | 0.9918 |

## A3_geometry_s4026 vs S03_yolo11s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.022 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.063 | 0.0000 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.037 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.108 | 0.0002 | 0.0002 | 0.0020 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.025 | 0.0001 | 0.0001 | 0.0002 |

## A3_geometry_s4026 vs S03_yolo11s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.1051 | 0.5257 | 0.7359 |
| accuracy_6class | McNemar | +0.019 | 0.5235 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.008 | 0.8230 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.003 | 0.1420 | 0.5679 | 0.5679 |

## A3_geometry_s4026 vs S04_densenet121: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0245 | 0.0981 | 0.0736 |
| accuracy_6class | McNemar | +0.017 | 0.0474 | 0.1422 | 0.1422 |
| fracture_detection | McNemar (binary fracture decision) | +0.006 | 0.2379 | 0.2379 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.025 | 0.0920 | 0.1840 | 0.2979 |

## A3_geometry_s4026 vs S04_densenet121: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7641 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.014 | 0.6291 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.033 | 0.4021 | 1.0000 | 1.0000 |

## A3_geometry_s4026 vs S05_efficientnet_b4: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0147 | 0.0293 | 0.0587 |
| accuracy_6class | McNemar | +0.037 | 0.0001 | 0.0003 | 0.0005 |
| fracture_detection | McNemar (binary fracture decision) | +0.013 | 0.0336 | 0.0336 | 0.2013 |
| macro_f1 | randomisation (swap per x-ray) | +0.072 | 0.0002 | 0.0006 | 0.0020 |

## A3_geometry_s4026 vs S05_efficientnet_b4: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0834 | 0.1669 | 0.6865 |
| accuracy_6class | McNemar | +0.062 | 0.0192 | 0.0766 | 0.1916 |
| fracture_detection | McNemar (binary fracture decision) | +0.033 | 0.0391 | 0.1172 | 0.3906 |
| macro_f1 | randomisation (swap per x-ray) | +0.048 | 0.2458 | 0.2458 | 1.0000 |

## A3_geometry_s4026 vs S06_convnext_tiny: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0045 | 0.0136 | 0.0227 |
| accuracy_6class | McNemar | +0.021 | 0.0115 | 0.0231 | 0.0477 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 0.4421 | 0.4421 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.043 | 0.0028 | 0.0112 | 0.0168 |

## A3_geometry_s4026 vs S06_convnext_tiny: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.4039 | 0.8078 | 1.0000 |
| accuracy_6class | McNemar | +0.024 | 0.2668 | 0.8005 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.6875 | 0.8078 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.051 | 0.1332 | 0.5327 | 1.0000 |

## A3_geometry_s4026 vs S07_unet_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.007 | 0.0028 | 0.0114 | 0.0189 |
| accuracy_6class | McNemar | +0.022 | 0.0095 | 0.0286 | 0.0477 |
| fracture_detection | McNemar (binary fracture decision) | +0.006 | 0.3449 | 0.3449 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.027 | 0.0596 | 0.1192 | 0.2979 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.020 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s4026 vs S07_unet_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.5722 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.007 | 0.8192 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.022 | 0.0001 | 0.0003 | 0.0005 |

## A3_geometry_s4026 vs S08_deeplabv3p_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0027 | 0.0108 | 0.0189 |
| accuracy_6class | McNemar | +0.023 | 0.0079 | 0.0178 | 0.0474 |
| fracture_detection | McNemar (binary fracture decision) | +0.014 | 0.0059 | 0.0178 | 0.0415 |
| macro_f1 | randomisation (swap per x-ray) | +0.027 | 0.0704 | 0.0704 | 0.2979 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.019 | 0.0000 | 0.0000 | 0.0000 |

## A3_geometry_s4026 vs S08_deeplabv3p_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7206 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.7539 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.024 | 0.0625 | 0.2500 | 0.5625 |
| macro_f1 | randomisation (swap per x-ray) | +0.014 | 0.6547 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.034 | 0.0070 | 0.0349 | 0.0418 |

## A3_geometry_s4026 vs S09_segformer_b2_s4026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0515 | 0.2574 | 0.1030 |
| accuracy_6class | McNemar | +0.008 | 0.4222 | 1.0000 | 0.8444 |
| fracture_detection | McNemar (binary fracture decision) | -0.001 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.011 | 0.4271 | 1.0000 | 0.8542 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.001 | 0.5946 | 1.0000 | 0.5946 |

## A3_geometry_s4026 vs S09_segformer_b2_s4026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.3704 | 0.7183 | 1.0000 |
| accuracy_6class | McNemar | +0.029 | 0.1796 | 0.7183 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.2891 | 0.7183 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.034 | 0.2144 | 0.7183 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.025 | 0.0108 | 0.0540 | 0.0540 |

## A3_geometry_s4026 vs S10_m0_convnext_unet_s4026: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7199 | 1.0000 | 0.7199 |
| accuracy_6class | McNemar | +0.004 | 0.6835 | 1.0000 | 0.8444 |
| fracture_detection | McNemar (binary fracture decision) | -0.003 | 0.6476 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.007 | 0.5839 | 1.0000 | 0.8542 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.0269 | 0.1343 | 0.0537 |

## A3_geometry_s4026 vs S10_m0_convnext_unet_s4026: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.9124 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.003 | 0.9136 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.9026 | 1.0000 | 0.9918 |
