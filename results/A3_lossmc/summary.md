# A3_lossmc: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 148.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.8412

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.996 ± 0.004 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.960 ± 0.015 | 0.938 |  |
| Fracture specificity | 0.994 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 88.7 | 86.7 ± 2.6 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.836 | 0.790 ± 0.037 | 0.788 |  |
| Garden I-II recall | 0.614 | 0.325 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.718 ± 0.011 | 0.715 |  |
| Dice, detected fractures only | 0.798 | 0.747 ± 0.004 | 0.762 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.196 ± 0.004 | 0.199 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.996 ± 0.004 | 0.999 | 0.981 |
| Fracture sensitivity | 0.966 | 0.966 ± 0.015 | 0.959 |  |
| Fracture specificity | 0.986 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 88.4 | 86.8 ± 2.4 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.833 | 0.790 ± 0.035 | 0.803 |  |
| Garden I-II recall | 0.614 | 0.325 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.719 ± 0.011 | 0.727 |  |
| Dice, detected fractures only | 0.798 | 0.745 ± 0.005 | 0.759 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.197 ± 0.004 | 0.203 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.7 | 0.836 | 0.614 | | | 86.2 |
| oracle | 88.7 | 0.833 | 0.596 | 0.004 | 1.8% of 564 | 87.6 |
| deletion | 42.9 | 0.196 | 0.000 | -0.666 | 86.2% of 564 | 34.3 |
| deletion control | 88.5 | 0.836 | 0.649 | -0.003 | 0.9% of 564 | 85.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
