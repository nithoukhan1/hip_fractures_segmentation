# Statistics: A3_geometry_seed_ensemble, S10_backbone_seed_ensemble, S09_segformer_seed_ensemble

95% intervals: cluster bootstrap over x-rays (2000 resamples, seed 2026); AUC also DeLong; 6-class accuracy also exact (Clopper-Pearson). Decisions use each run's OOF threshold.

## A3_geometry_seed_ensemble: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.997 | 0.994–0.999 |
| fracture_sensitivity | 0.976 | 0.965–0.987 |
| fracture_specificity | 0.983 | 0.968–0.995 |
| accuracy_6class | 0.890 | 0.871–0.907 |
| macro_f1 | 0.834 | 0.800–0.862 |
| balanced_accuracy | 0.817 | 0.780–0.851 |
| kappa | 0.855 | 0.830–0.877 |
| dice_fractured_mean | 0.775 | 0.763–0.787 |
| dice_detected_mean | 0.794 | 0.785–0.803 |
| garden12_recall | 0.614 | 0.484–0.739 |
| auc_fracture (DeLong) | 0.997 | 0.995–0.999 |
| accuracy_6class (exact) | 928/1043 = 0.890 | 0.869–0.908 |

## A3_geometry_seed_ensemble: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.979 | 0.952–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.876 | 0.830–0.917 |
| macro_f1 | 0.806 | 0.727–0.868 |
| balanced_accuracy | 0.783 | 0.717–0.848 |
| kappa | 0.842 | 0.784–0.892 |
| dice_fractured_mean | 0.732 | 0.703–0.758 |
| dice_detected_mean | 0.747 | 0.723–0.769 |
| garden12_recall | 0.312 | 0.083–0.556 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 184/210 = 0.876 | 0.824–0.918 |

## S10_backbone_seed_ensemble: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.993–0.999 |
| fracture_sensitivity | 0.975 | 0.963–0.987 |
| fracture_specificity | 0.992 | 0.981–1.000 |
| accuracy_6class | 0.894 | 0.874–0.911 |
| macro_f1 | 0.841 | 0.807–0.869 |
| balanced_accuracy | 0.824 | 0.787–0.857 |
| kappa | 0.860 | 0.835–0.882 |
| dice_fractured_mean | 0.776 | 0.763–0.788 |
| dice_detected_mean | 0.796 | 0.786–0.805 |
| garden12_recall | 0.614 | 0.481–0.741 |
| auc_fracture (DeLong) | 0.996 | 0.994–0.999 |
| accuracy_6class (exact) | 932/1043 = 0.894 | 0.873–0.912 |

## S10_backbone_seed_ensemble: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.997–1.000 |
| fracture_sensitivity | 0.979 | 0.952–1.000 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.867 | 0.817–0.911 |
| macro_f1 | 0.770 | 0.685–0.840 |
| balanced_accuracy | 0.752 | 0.688–0.817 |
| kappa | 0.829 | 0.768–0.884 |
| dice_fractured_mean | 0.739 | 0.712–0.763 |
| dice_detected_mean | 0.755 | 0.734–0.774 |
| garden12_recall | 0.250 | 0.059–0.500 |
| auc_fracture (DeLong) | 0.999 | 0.998–1.000 |
| accuracy_6class (exact) | 182/210 = 0.867 | 0.813–0.910 |

## S09_segformer_seed_ensemble: oof (1043 femurs, 701 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.996 | 0.993–0.999 |
| fracture_sensitivity | 0.969 | 0.956–0.981 |
| fracture_specificity | 0.989 | 0.977–0.997 |
| accuracy_6class | 0.878 | 0.859–0.896 |
| macro_f1 | 0.813 | 0.779–0.843 |
| balanced_accuracy | 0.806 | 0.772–0.839 |
| kappa | 0.840 | 0.815–0.863 |
| dice_fractured_mean | 0.764 | 0.751–0.777 |
| dice_detected_mean | 0.788 | 0.779–0.797 |
| garden12_recall | 0.526 | 0.396–0.667 |
| auc_fracture (DeLong) | 0.996 | 0.993–0.999 |
| accuracy_6class (exact) | 916/1043 = 0.878 | 0.857–0.897 |

## S09_segformer_seed_ensemble: test_ensemble (210 femurs, 146 x-rays)

| Metric | Estimate | 95% CI |
|---|---|---|
| auc_fracture | 0.999 | 0.996–1.000 |
| fracture_sensitivity | 0.972 | 0.944–0.993 |
| fracture_specificity | 1.000 | 1.000–1.000 |
| accuracy_6class | 0.881 | 0.834–0.923 |
| macro_f1 | 0.808 | 0.723–0.873 |
| balanced_accuracy | 0.786 | 0.718–0.854 |
| kappa | 0.848 | 0.789–0.900 |
| dice_fractured_mean | 0.732 | 0.704–0.758 |
| dice_detected_mean | 0.753 | 0.732–0.771 |
| garden12_recall | 0.375 | 0.125–0.625 |
| auc_fracture (DeLong) | 0.999 | 0.997–1.000 |
| accuracy_6class (exact) | 185/210 = 0.881 | 0.829–0.921 |

## Calibration: temperature scaling fitted on each run's OOF femurs

| Run | Temperature | Femurs | ECE before → after | Brier before → after | NLL before → after |
|---|---|---|---|---|---|
| A3_geometry_seed_ensemble | 2.47 | OOF (fitted here): 1043 | 0.078 → 0.023 | 0.191 → 0.177 | 0.658 → 0.388 |
| A3_geometry_seed_ensemble | 2.47 | test ensemble: 210 | 0.087 → 0.043 | 0.190 → 0.184 | 0.491 → 0.372 |
| S10_backbone_seed_ensemble | 2.85 | OOF (fitted here): 1043 | 0.075 → 0.024 | 0.194 → 0.181 | 0.740 → 0.388 |
| S10_backbone_seed_ensemble | 2.85 | test ensemble: 210 | 0.087 → 0.049 | 0.212 → 0.196 | 0.564 → 0.382 |
| S09_segformer_seed_ensemble | 2.08 | OOF (fitted here): 1043 | 0.074 → 0.046 | 0.197 → 0.190 | 0.606 → 0.419 |
| S09_segformer_seed_ensemble | 2.08 | test ensemble: 210 | 0.084 → 0.094 | 0.197 → 0.201 | 0.512 → 0.415 |

ECE: 15 equal-width bins of the top-class probability. The temperature keeps each femur's most probable class, and no threshold or decision uses it: it is reported only.

## A3_geometry_seed_ensemble vs S10_backbone_seed_ensemble: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.6728 | 1.0000 |
| accuracy_6class | McNemar | -0.004 | 0.6440 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | -0.002 | 0.7744 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.006 | 0.5415 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.000 | 0.2920 | 1.0000 |

## A3_geometry_seed_ensemble vs S10_backbone_seed_ensemble: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | -0.000 | 0.8644 | 1.0000 |
| accuracy_6class | McNemar | +0.010 | 0.7539 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.000 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.036 | 0.1348 | 0.6739 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | -0.007 | 0.6527 | 1.0000 |

## A3_geometry_seed_ensemble vs S09_segformer_seed_ensemble: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.001 | 0.5936 | 1.0000 |
| accuracy_6class | McNemar | +0.012 | 0.1263 | 0.3790 |
| fracture_detection | McNemar (binary fracture decision) | +0.003 | 0.6776 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | +0.021 | 0.0892 | 0.3567 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.011 | 0.0005 | 0.0025 |

## A3_geometry_seed_ensemble vs S09_segformer_seed_ensemble: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7252 | 1.0000 |
| accuracy_6class | McNemar | -0.005 | 1.0000 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.002 | 0.8854 | 1.0000 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.000 | 0.0731 | 0.3655 |

## S10_backbone_seed_ensemble vs S09_segformer_seed_ensemble: oof

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7960 | 0.7960 |
| accuracy_6class | McNemar | +0.015 | 0.0559 | 0.1677 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 0.3593 | 0.7186 |
| macro_f1 | randomisation (swap per x-ray) | +0.028 | 0.0364 | 0.1456 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.012 | 0.0000 | 0.0001 |

## S10_backbone_seed_ensemble vs S09_segformer_seed_ensemble: test_ensemble

| Endpoint | Test | Difference (A − B) | p | p (Holm) |
|---|---|---|---|---|
| auc_fracture | DeLong | +0.000 | 0.7246 | 1.0000 |
| accuracy_6class | McNemar | -0.014 | 0.5811 | 1.0000 |
| fracture_detection | McNemar (binary fracture decision) | +0.005 | 1.0000 | 1.0000 |
| macro_f1 | randomisation (swap per x-ray) | -0.038 | 0.2390 | 0.9558 |
| dice_fractured | Wilcoxon signed-rank (Pratt), fractured femurs, missed = 0 | +0.007 | 0.1321 | 0.6603 |
