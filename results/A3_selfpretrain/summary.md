# A3_selfpretrain: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 276.5 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.3469

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.997 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.974 | 0.977 ± 0.009 | 0.986 |  |
| Fracture specificity | 0.978 | 0.969 ± 0.024 | 0.969 |  |
| 6-class accuracy (%) | 86.7 | 85.5 ± 1.1 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.808 | 0.773 ± 0.020 | 0.785 |  |
| Garden I-II recall | 0.561 | 0.325 ± 0.093 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.726 ± 0.007 | 0.735 |  |
| Dice, detected fractures only | 0.788 | 0.743 ± 0.007 | 0.745 | 0.77 |
| NSD at 10 px, fractured femurs | 0.236 | 0.194 ± 0.006 | 0.202 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.997 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.968 | 0.975 ± 0.008 | 0.972 |  |
| Fracture specificity | 0.978 | 0.972 ± 0.023 | 1.000 |  |
| 6-class accuracy (%) | 86.4 | 85.6 ± 1.1 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.805 | 0.774 ± 0.021 | 0.780 |  |
| Garden I-II recall | 0.561 | 0.325 ± 0.093 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.765 | 0.725 ± 0.006 | 0.733 |  |
| Dice, detected fractures only | 0.791 | 0.744 ± 0.007 | 0.754 | 0.77 |
| NSD at 10 px, fractured femurs | 0.236 | 0.194 ± 0.006 | 0.202 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 86.7 | 0.808 | 0.561 | | | 86.2 |
| oracle | 87.8 | 0.818 | 0.561 | 0.009 | 1.3% of 549 | 88.6 |
| deletion | 44.1 | 0.240 | 0.088 | -0.658 | 82.3% of 549 | 38.6 |
| deletion control | 86.6 | 0.807 | 0.561 | -0.001 | 0.9% of 549 | 86.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
