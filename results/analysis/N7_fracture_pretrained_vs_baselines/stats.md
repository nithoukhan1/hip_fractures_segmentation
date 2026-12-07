# Statistics: N7_fracture_pretrained, S10_m0_convnext_unet, A1_m0_deletion, S01_yolov8s_seg_1024, S02_yolov8s_seg_640, S03_yolo11s_seg_1024, S04_densenet121, S05_efficientnet_b4, S06_convnext_tiny, S07_unet_r34, S08_deeplabv3p_r34, S09_segformer_b2

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## N7_fracture_pretrained: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.995 | 0.991–0.997 |
| fracture_sensitivity | 0.963 | 0.949–0.976 |
| fracture_specificity | 0.983 | 0.968–0.995 |
| accuracy_6class | 0.871 | 0.851–0.889 |
| macro_f1 | 0.810 | 0.776–0.841 |
| balanced_accuracy | 0.792 | 0.756–0.828 |
| kappa | 0.829 | 0.804–0.853 |
| dice_fractured_mean | 0.768 | 0.755–0.781 |
| dice_detected_mean | 0.797 | 0.789–0.806 |
| garden12_recall | 0.561 | 0.431–0.690 |
| auc_fracture (DeLong) | 0.995 | 0.991–0.998 |
| accuracy_6class (exact) | 908/1043 = 0.871 | 0.849–0.890 |

## N7_fracture_pretrained: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.998–1.000 |
| fracture_sensitivity | 0.979 | 0.952–1.000 |
| fracture_specificity | 0.985 | 0.949–1.000 |
| accuracy_6class | 0.848 | 0.798–0.893 |
| macro_f1 | 0.748 | 0.666–0.818 |
| balanced_accuracy | 0.738 | 0.674–0.803 |
| kappa | 0.805 | 0.743–0.862 |
| dice_fractured_mean | 0.732 | 0.703–0.759 |
| dice_detected_mean | 0.747 | 0.724–0.770 |
| garden12_recall | 0.250 | 0.059–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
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
| N7_fracture_pretrained | 3.05 | OOF (fitted here): 1043 | 0.111 → 0.043 | 0.238 → 0.205 | 0.938 → 0.439 |
| N7_fracture_pretrained | 3.05 | test ensemble: 210 | 0.107 → 0.056 | 0.245 → 0.223 | 0.739 → 0.442 |
| N7_fracture_pretrained | 3.05 | test fold models: 5 models | 0.146 → 0.064 (SD 0.018 → 0.010) | 0.295 → 0.247 (SD 0.032 → 0.025) | 1.175 → 0.519 (SD 0.172 → 0.054) |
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
| S09_segformer_b2 | 2.39 | OOF (fitted here): 1043 | 0.096 → 0.050 | 0.221 → 0.209 | 0.804 → 0.475 |
| S09_segformer_b2 | 2.39 | test ensemble: 210 | 0.074 → 0.084 | 0.191 → 0.198 | 0.530 → 0.420 |
| S09_segformer_b2 | 2.39 | test fold models: 5 models | 0.115 → 0.064 (SD 0.011 → 0.013) | 0.243 → 0.223 (SD 0.023 → 0.020) | 0.852 → 0.489 (SD 0.086 → 0.035) |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.
S01_yolov8s_seg_1024: not applicable, 99 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S02_yolov8s_seg_640: not applicable, 81 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S03_yolo11s_seg_1024: not applicable, 73 of 1043 OOF femurs give their true class probability 0, so the NLL is undefined (YOLO-style confidences: no probability for a class without an instance).
S05_efficientnet_b4: 1 of 1043 OOF femurs have their true class probability written as 0 (the per-case files keep 8 decimals, so it is below 5e-9); it is read as 1e-12, like every written 0.

p (Holm, family): p_holm_family: Holm across the 11 compared pairs, each endpoint and scope separately (an endpoint counts only where it was tested).

## N7_fracture_pretrained vs S10_m0_convnext_unet: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.9682 | 0.9682 | 1.0000 |
| accuracy_6class | McNemar | -0.013 | 0.1143 | 0.3428 | 0.7998 |
| fracture_detection | McNemar (binary fracture decision) | -0.009 | 0.0636 | 0.2543 | 0.5085 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.2667 | 0.5335 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.008 | 0.0006 | 0.0031 | 0.0031 |

## N7_fracture_pretrained vs S10_m0_convnext_unet: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7162 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.3877 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.014 | 0.2500 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.031 | 0.3105 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.012 | 0.5341 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs A1_m0_deletion: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.7064 | 0.7064 | 1.0000 |
| accuracy_6class | McNemar | -0.012 | 0.1766 | 0.7064 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.007 | 0.2100 | 0.7064 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.015 | 0.3181 | 0.7064 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.010 | 0.0030 | 0.0152 | 0.0061 |

## N7_fracture_pretrained vs A1_m0_deletion: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3045 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.035 | 0.1700 | 0.8498 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.006 | 0.8021 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S01_yolov8s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.020 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.038 | 0.0004 | 0.0011 | 0.0033 |
| fracture_detection | McNemar (binary fracture decision) | +0.030 | 0.0000 | 0.0002 | 0.0005 |
| macro_f1 | randomisation (swap per x-ray) | +0.066 | 0.0006 | 0.0012 | 0.0060 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.028 | 0.0014 | 0.0014 | 0.0054 |

## N7_fracture_pretrained vs S01_yolov8s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0807 | 0.3229 | 0.7630 |
| accuracy_6class | McNemar | -0.033 | 0.2100 | 0.6301 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7266 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.097 | 0.0282 | 0.1410 | 0.3101 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.007 | 0.5617 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S02_yolov8s_seg_640: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.019 | 0.0000 | 0.0000 | 0.0000 |
| accuracy_6class | McNemar | +0.044 | 0.0000 | 0.0001 | 0.0003 |
| fracture_detection | McNemar (binary fracture decision) | +0.023 | 0.0004 | 0.0012 | 0.0035 |
| macro_f1 | randomisation (swap per x-ray) | +0.059 | 0.0010 | 0.0020 | 0.0090 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.022 | 0.0013 | 0.0020 | 0.0054 |

## N7_fracture_pretrained vs S02_yolov8s_seg_640: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0674 | 0.3368 | 0.7411 |
| accuracy_6class | McNemar | +0.010 | 0.8318 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.019 | 0.3438 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.040 | 0.3401 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.001 | 0.8792 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S03_yolo11s_seg_1024: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.021 | 0.0000 | 0.0000 | 0.0001 |
| accuracy_6class | McNemar | +0.049 | 0.0000 | 0.0000 | 0.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.033 | 0.0000 | 0.0000 | 0.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.091 | 0.0002 | 0.0004 | 0.0022 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.025 | 0.0002 | 0.0004 | 0.0013 |

## N7_fracture_pretrained vs S03_yolo11s_seg_1024: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.1087 | 0.5433 | 0.8693 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.7266 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.053 | 0.1912 | 0.7646 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.5968 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S04_densenet121: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.003 | 0.1169 | 0.4675 | 0.4675 |
| accuracy_6class | McNemar | +0.003 | 0.8221 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.001 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.008 | 0.5715 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S04_densenet121: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7533 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.010 | 0.8145 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.012 | 0.7471 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S05_efficientnet_b4: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.004 | 0.0761 | 0.1522 | 0.3805 |
| accuracy_6class | McNemar | +0.023 | 0.0210 | 0.0629 | 0.1678 |
| fracture_detection | McNemar (binary fracture decision) | +0.009 | 0.1877 | 0.1877 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.055 | 0.0010 | 0.0040 | 0.0090 |

## N7_fracture_pretrained vs S05_efficientnet_b4: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.006 | 0.0763 | 0.2289 | 0.7630 |
| accuracy_6class | McNemar | +0.038 | 0.2005 | 0.4010 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.038 | 0.0215 | 0.0859 | 0.2363 |
| macro_f1 | randomisation (swap per x-ray) | +0.004 | 0.9300 | 0.9300 | 1.0000 |

## N7_fracture_pretrained vs S06_convnext_tiny: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0464 | 0.1855 | 0.2783 |
| accuracy_6class | McNemar | +0.007 | 0.5154 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.027 | 0.0768 | 0.2304 | 0.5375 |

## N7_fracture_pretrained vs S06_convnext_tiny: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.001 | 0.3045 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | +0.000 | 1.0000 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.006 | 0.8010 | 1.0000 | 1.0000 |

## N7_fracture_pretrained vs S07_unet_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0337 | 0.1349 | 0.2698 |
| accuracy_6class | McNemar | +0.008 | 0.4505 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.001 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.010 | 0.4855 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.020 | 0.0000 | 0.0000 | 0.0000 |

## N7_fracture_pretrained vs S07_unet_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.5037 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.019 | 0.4807 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.051 | 0.1288 | 0.5151 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.021 | 0.0008 | 0.0039 | 0.0062 |

## N7_fracture_pretrained vs S08_deeplabv3p_r34: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.005 | 0.0359 | 0.1435 | 0.2698 |
| accuracy_6class | McNemar | +0.009 | 0.4069 | 0.8138 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.010 | 0.1325 | 0.3975 | 0.9275 |
| macro_f1 | randomisation (swap per x-ray) | +0.010 | 0.4975 | 0.8138 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.019 | 0.0002 | 0.0012 | 0.0014 |

## N7_fracture_pretrained vs S08_deeplabv3p_r34: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.7900 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.6291 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.029 | 0.0703 | 0.2812 | 0.7031 |
| macro_f1 | randomisation (swap per x-ray) | -0.031 | 0.3155 | 0.9466 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.033 | 0.0253 | 0.1263 | 0.1769 |

## N7_fracture_pretrained vs S09_segformer_b2: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.7997 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.009 | 0.3912 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.004 | 0.5413 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.007 | 0.6367 | 1.0000 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.002 | 0.0720 | 0.3600 | 0.0720 |

## N7_fracture_pretrained vs S09_segformer_b2: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) | p (Holm, family) |
|---|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.6230 | 1.0000 | 1.0000 |
| accuracy_6class | McNemar | -0.033 | 0.0923 | 0.4309 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.010 | 0.5000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.057 | 0.0862 | 0.4309 | 0.8618 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.005 | 0.4922 | 1.0000 | 1.0000 |
