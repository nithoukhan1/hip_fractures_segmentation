# A3D_dysample: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3D`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3D: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 173.7 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.8530

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.997 ± 0.001 | 0.998 | 0.981 |
| Fracture sensitivity | 0.962 | 0.961 ± 0.008 | 0.952 |  |
| Fracture specificity | 0.994 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 89.1 | 86.5 ± 1.1 | 87.6 | 86.2 |
| 6-class macro-F1 | 0.834 | 0.783 ± 0.026 | 0.791 |  |
| Garden I-II recall | 0.667 | 0.325 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.725 ± 0.005 | 0.727 |  |
| Dice, detected fractures only | 0.801 | 0.754 ± 0.001 | 0.763 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.199 ± 0.006 | 0.205 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.997 ± 0.001 | 0.998 | 0.981 |
| Fracture sensitivity | 0.968 | 0.968 ± 0.009 | 0.972 |  |
| Fracture specificity | 0.986 | 0.982 ± 0.013 | 1.000 |  |
| 6-class accuracy (%) | 89.1 | 86.3 ± 1.2 | 88.1 | 86.2 |
| 6-class macro-F1 | 0.836 | 0.783 ± 0.022 | 0.801 |  |
| Garden I-II recall | 0.684 | 0.325 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.774 | 0.728 ± 0.006 | 0.735 |  |
| Dice, detected fractures only | 0.799 | 0.752 ± 0.003 | 0.756 | 0.77 |
| NSD at 10 px, fractured femurs | 0.244 | 0.200 ± 0.007 | 0.208 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 89.1 | 0.834 | 0.667 | | | 87.6 |
| oracle | 88.5 | 0.822 | 0.579 | 0.000 | 2.1% of 568 | 87.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
