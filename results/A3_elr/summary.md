# A3_elr: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 139.2 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.9734

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.994 ± 0.006 | 0.998 | 0.981 |
| Fracture sensitivity | 0.974 | 0.963 ± 0.010 | 0.931 |  |
| Fracture specificity | 0.981 | 0.985 ± 0.019 | 1.000 |  |
| 6-class accuracy (%) | 86.8 | 85.7 ± 1.7 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.792 | 0.778 ± 0.029 | 0.766 |  |
| Garden I-II recall | 0.491 | 0.325 ± 0.093 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.764 | 0.714 ± 0.006 | 0.706 |  |
| Dice, detected fractures only | 0.785 | 0.742 ± 0.003 | 0.758 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.193 ± 0.004 | 0.199 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.994 ± 0.006 | 0.998 | 0.981 |
| Fracture sensitivity | 0.976 | 0.975 ± 0.010 | 0.979 |  |
| Fracture specificity | 0.967 | 0.978 ± 0.018 | 1.000 |  |
| 6-class accuracy (%) | 86.5 | 85.8 ± 2.2 | 87.6 | 86.2 |
| 6-class macro-F1 | 0.793 | 0.779 ± 0.035 | 0.798 |  |
| Garden I-II recall | 0.491 | 0.325 ± 0.093 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.765 | 0.718 ± 0.006 | 0.729 |  |
| Dice, detected fractures only | 0.783 | 0.736 ± 0.004 | 0.745 | 0.77 |
| NSD at 10 px, fractured femurs | 0.234 | 0.194 ± 0.005 | 0.202 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 86.8 | 0.792 | 0.491 | | | 85.7 |
| oracle | 87.7 | 0.804 | 0.509 | 0.014 | 1.5% of 549 | 86.2 |
| deletion | 45.6 | 0.261 | 0.105 | -0.615 | 81.2% of 549 | 34.3 |
| deletion control | 86.8 | 0.793 | 0.491 | 0.000 | 1.1% of 549 | 85.7 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
