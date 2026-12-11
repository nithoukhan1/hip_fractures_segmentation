# S10_selfpretrain: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 261.4 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0192

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 1.000 | 0.981 |
| Fracture sensitivity | 0.978 | 0.986 ± 0.008 | 1.000 |  |
| Fracture specificity | 0.983 | 0.988 ± 0.013 | 0.954 |  |
| 6-class accuracy (%) | 88.1 | 85.5 ± 1.3 | 84.3 | 86.2 |
| 6-class macro-F1 | 0.827 | 0.776 ± 0.023 | 0.762 |  |
| Garden I-II recall | 0.596 | 0.400 ± 0.071 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.779 | 0.730 ± 0.005 | 0.738 |  |
| Dice, detected fractures only | 0.796 | 0.740 ± 0.003 | 0.738 | 0.77 |
| NSD at 10 px, fractured femurs | 0.238 | 0.194 ± 0.006 | 0.200 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 1.000 | 0.981 |
| Fracture sensitivity | 0.960 | 0.968 ± 0.008 | 0.979 |  |
| Fracture specificity | 0.986 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 87.4 | 84.8 ± 0.9 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.818 | 0.758 ± 0.014 | 0.748 |  |
| Garden I-II recall | 0.561 | 0.338 ± 0.095 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.722 ± 0.004 | 0.734 |  |
| Dice, detected fractures only | 0.803 | 0.745 ± 0.004 | 0.749 | 0.77 |
| NSD at 10 px, fractured femurs | 0.236 | 0.191 ± 0.006 | 0.198 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.1 | 0.827 | 0.596 | | | 84.3 |
| deletion | 63.8 | 0.459 | 0.175 | -0.432 | 50.0% of 562 | 57.1 |
| deletion control | 87.5 | 0.817 | 0.579 | -0.005 | 1.2% of 562 | 85.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
