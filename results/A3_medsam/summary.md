# A3_medsam: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 29.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.9040

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.960 | 0.961 ± 0.018 | 0.945 |  |
| Fracture specificity | 0.989 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 88.7 | 86.1 ± 1.1 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.837 | 0.775 ± 0.018 | 0.773 |  |
| Garden I-II recall | 0.632 | 0.300 ± 0.052 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.766 | 0.713 ± 0.011 | 0.712 |  |
| Dice, detected fractures only | 0.798 | 0.742 ± 0.005 | 0.753 | 0.77 |
| NSD at 10 px, fractured femurs | 0.236 | 0.185 ± 0.008 | 0.190 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.972 ± 0.011 | 0.972 |  |
| Fracture specificity | 0.975 | 0.985 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 88.3 | 86.2 ± 1.1 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.833 | 0.775 ± 0.017 | 0.775 |  |
| Garden I-II recall | 0.632 | 0.300 ± 0.052 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.769 | 0.719 ± 0.008 | 0.724 |  |
| Dice, detected fractures only | 0.797 | 0.739 ± 0.004 | 0.745 | 0.77 |
| NSD at 10 px, fractured femurs | 0.237 | 0.187 ± 0.008 | 0.193 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.7 | 0.837 | 0.632 | | | 86.7 |
| oracle | 88.5 | 0.830 | 0.579 | 0.000 | 2.1% of 566 | 85.7 |
| deletion | 45.3 | 0.231 | 0.018 | -0.618 | 82.2% of 566 | 34.8 |
| deletion control | 88.3 | 0.837 | 0.649 | -0.004 | 1.4% of 566 | 86.7 |
| unrefined | 88.8 | 0.836 | 0.632 | 0.005 | 0.5% of 566 | 87.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
