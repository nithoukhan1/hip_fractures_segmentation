# A3G_geometry_no_region: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3G`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3G: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 146.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0094

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.999 ± 0.001 | 1.000 | 0.981 |
| Fracture sensitivity | 0.978 | 0.978 ± 0.006 | 0.993 |  |
| Fracture specificity | 0.981 | 0.994 ± 0.008 | 0.985 |  |
| 6-class accuracy (%) | 87.4 | 85.3 ± 1.3 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.811 | 0.767 ± 0.015 | 0.801 |  |
| Garden I-II recall | 0.632 | 0.312 ± 0.044 | 0.438 |  |
| Dice, fractured femurs (missed = 0) | 0.779 | 0.729 ± 0.005 | 0.740 |  |
| Dice, detected fractures only | 0.796 | 0.745 ± 0.002 | 0.745 | 0.77 |
| NSD at 10 px, fractured femurs | 0.245 | 0.191 ± 0.003 | 0.196 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.999 ± 0.001 | 1.000 | 0.981 |
| Fracture sensitivity | 0.960 | 0.961 ± 0.008 | 0.966 |  |
| Fracture specificity | 0.989 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 87.2 | 84.7 ± 1.7 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.805 | 0.754 ± 0.022 | 0.772 |  |
| Garden I-II recall | 0.579 | 0.287 ± 0.056 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.773 | 0.721 ± 0.005 | 0.729 |  |
| Dice, detected fractures only | 0.805 | 0.750 ± 0.004 | 0.755 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.189 ± 0.002 | 0.194 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.4 | 0.811 | 0.632 | | | 87.1 |
| oracle | 87.4 | 0.811 | 0.632 | 0.000 | 0.0% of 556 | 87.6 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
