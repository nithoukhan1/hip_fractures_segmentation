# S10_lossmc: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 146.4 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0241

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.985 | 0.983 ± 0.004 | 0.986 |  |
| Fracture specificity | 0.981 | 0.988 ± 0.013 | 0.985 |  |
| 6-class accuracy (%) | 88.0 | 85.5 ± 0.7 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.825 | 0.778 ± 0.022 | 0.785 |  |
| Garden I-II recall | 0.684 | 0.362 ± 0.120 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.784 | 0.730 ± 0.006 | 0.741 |  |
| Dice, detected fractures only | 0.796 | 0.742 ± 0.005 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.248 | 0.190 ± 0.009 | 0.200 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.971 | 0.971 ± 0.009 | 0.986 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 87.7 | 85.1 ± 0.7 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.821 | 0.771 ± 0.022 | 0.788 |  |
| Garden I-II recall | 0.649 | 0.350 ± 0.114 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.779 | 0.726 ± 0.008 | 0.741 |  |
| Dice, detected fractures only | 0.803 | 0.748 ± 0.003 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.247 | 0.189 ± 0.009 | 0.200 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.0 | 0.825 | 0.684 | | | 86.2 |
| deletion | 66.9 | 0.475 | 0.140 | -0.379 | 43.8% of 562 | 62.4 |
| deletion control | 87.7 | 0.822 | 0.684 | -0.003 | 1.2% of 562 | 86.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
