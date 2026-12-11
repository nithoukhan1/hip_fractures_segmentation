# A3_segformer: summary

Network `slg:mit_b2:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 165.9 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.8578

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.970 ± 0.010 | 0.945 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 86.2 | 86.4 ± 2.0 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.791 | 0.790 ± 0.024 | 0.783 |  |
| Garden I-II recall | 0.526 | 0.412 ± 0.034 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.765 | 0.716 ± 0.011 | 0.711 |  |
| Dice, detected fractures only | 0.793 | 0.738 ± 0.006 | 0.752 | 0.77 |
| NSD at 10 px, fractured femurs | 0.231 | 0.188 ± 0.006 | 0.191 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.971 | 0.979 ± 0.010 | 0.993 |  |
| Fracture specificity | 0.978 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 86.1 | 86.6 ± 1.9 | 88.1 | 86.2 |
| 6-class macro-F1 | 0.792 | 0.791 ± 0.026 | 0.801 |  |
| Garden I-II recall | 0.526 | 0.412 ± 0.034 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.769 | 0.720 ± 0.010 | 0.736 |  |
| Dice, detected fractures only | 0.792 | 0.735 ± 0.006 | 0.741 | 0.77 |
| NSD at 10 px, fractured femurs | 0.232 | 0.189 ± 0.006 | 0.201 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 86.2 | 0.791 | 0.526 | | | 86.7 |
| oracle | 87.7 | 0.814 | 0.561 | 0.013 | 0.2% of 540 | 85.7 |
| deletion | 38.6 | 0.173 | 0.000 | -0.696 | 94.3% of 540 | 31.9 |
| deletion control | 85.9 | 0.790 | 0.544 | -0.004 | 1.1% of 540 | 87.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
