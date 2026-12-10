# A3_geometry_1152: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 1152 x 768, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 337.0 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.8720

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.966 | 0.974 ± 0.008 | 0.945 |  |
| Fracture specificity | 0.989 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 87.9 | 86.2 ± 1.3 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.817 | 0.789 ± 0.015 | 0.809 |  |
| Garden I-II recall | 0.579 | 0.362 ± 0.112 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.731 ± 0.006 | 0.724 |  |
| Dice, detected fractures only | 0.794 | 0.750 ± 0.004 | 0.767 | 0.77 |
| NSD at 10 px, fractured femurs | 0.239 | 0.202 ± 0.004 | 0.205 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.976 | 0.982 ± 0.004 | 0.993 |  |
| Fracture specificity | 0.975 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 87.8 | 86.5 ± 1.2 | 89.0 | 86.2 |
| 6-class macro-F1 | 0.816 | 0.793 ± 0.012 | 0.834 |  |
| Garden I-II recall | 0.579 | 0.375 ± 0.088 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.772 | 0.735 ± 0.005 | 0.746 |  |
| Dice, detected fractures only | 0.791 | 0.749 ± 0.005 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.204 ± 0.005 | 0.211 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.9 | 0.817 | 0.579 | | | 86.7 |
| oracle | 88.5 | 0.819 | 0.544 | 0.006 | 1.6% of 558 | 85.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
