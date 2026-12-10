# S10_m0_convnext_unet_s4026: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 145.8 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0522

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.999 ± 0.000 | 0.999 | 0.981 |
| Fracture sensitivity | 0.975 | 0.972 ± 0.010 | 0.986 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.008 | 0.969 |  |
| 6-class accuracy (%) | 88.1 | 85.3 ± 1.6 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.820 | 0.760 ± 0.015 | 0.789 |  |
| Garden I-II recall | 0.614 | 0.287 ± 0.095 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.780 | 0.728 ± 0.005 | 0.740 |  |
| Dice, detected fractures only | 0.800 | 0.748 ± 0.004 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.193 ± 0.008 | 0.200 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.999 ± 0.000 | 0.999 | 0.981 |
| Fracture sensitivity | 0.960 | 0.964 ± 0.009 | 0.972 |  |
| Fracture specificity | 0.986 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 87.7 | 85.0 ± 1.6 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.816 | 0.755 ± 0.016 | 0.785 |  |
| Garden I-II recall | 0.579 | 0.275 ± 0.095 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.773 | 0.722 ± 0.004 | 0.734 |  |
| Dice, detected fractures only | 0.805 | 0.749 ± 0.004 | 0.755 | 0.77 |
| NSD at 10 px, fractured femurs | 0.241 | 0.191 ± 0.006 | 0.197 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.1 | 0.820 | 0.614 | | | 86.7 |
| deletion | 58.8 | 0.382 | 0.140 | -0.474 | 57.7% of 562 | 53.3 |
| deletion control | 87.8 | 0.813 | 0.579 | -0.009 | 1.4% of 562 | 86.7 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
