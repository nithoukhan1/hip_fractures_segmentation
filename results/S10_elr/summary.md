# S10_elr: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 135.2 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0001

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.992 | 0.997 ± 0.002 | 1.000 | 0.981 |
| Fracture sensitivity | 0.981 | 0.981 ± 0.003 | 1.000 |  |
| Fracture specificity | 0.986 | 0.988 ± 0.007 | 0.985 |  |
| 6-class accuracy (%) | 87.3 | 86.2 ± 1.1 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.814 | 0.788 ± 0.023 | 0.797 |  |
| Garden I-II recall | 0.614 | 0.388 ± 0.028 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.775 | 0.725 ± 0.007 | 0.732 |  |
| Dice, detected fractures only | 0.790 | 0.739 ± 0.006 | 0.732 | 0.77 |
| NSD at 10 px, fractured femurs | 0.239 | 0.193 ± 0.004 | 0.196 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.992 | 0.997 ± 0.002 | 1.000 | 0.981 |
| Fracture sensitivity | 0.963 | 0.960 ± 0.013 | 0.959 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 86.7 | 85.4 ± 1.6 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.806 | 0.775 ± 0.034 | 0.761 |  |
| Garden I-II recall | 0.561 | 0.338 ± 0.056 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.717 ± 0.009 | 0.720 |  |
| Dice, detected fractures only | 0.799 | 0.747 ± 0.002 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.238 | 0.190 ± 0.005 | 0.192 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.3 | 0.814 | 0.614 | | | 86.7 |
| deletion | 63.0 | 0.458 | 0.263 | -0.451 | 50.6% of 553 | 55.7 |
| deletion control | 87.0 | 0.808 | 0.614 | -0.004 | 1.1% of 553 | 88.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
