# A3A_attention_pool: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3A`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3A: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 151.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.4334

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.972 | 0.972 ± 0.010 | 0.979 |  |
| Fracture specificity | 0.989 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 87.8 | 86.4 ± 1.5 | 88.1 | 86.2 |
| 6-class macro-F1 | 0.811 | 0.781 ± 0.030 | 0.810 |  |
| Garden I-II recall | 0.561 | 0.325 ± 0.093 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.724 ± 0.005 | 0.738 |  |
| Dice, detected fractures only | 0.792 | 0.745 ± 0.006 | 0.753 | 0.77 |
| NSD at 10 px, fractured femurs | 0.242 | 0.199 ± 0.009 | 0.206 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.971 | 0.971 ± 0.009 | 0.979 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 87.7 | 86.4 ± 1.5 | 88.1 | 86.2 |
| 6-class macro-F1 | 0.810 | 0.781 ± 0.030 | 0.810 |  |
| Garden I-II recall | 0.561 | 0.325 ± 0.093 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.769 | 0.724 ± 0.005 | 0.738 |  |
| Dice, detected fractures only | 0.793 | 0.746 ± 0.006 | 0.753 | 0.77 |
| NSD at 10 px, fractured femurs | 0.242 | 0.198 ± 0.009 | 0.206 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.8 | 0.811 | 0.561 | | | 88.1 |
| oracle | 88.9 | 0.835 | 0.596 | 0.006 | 2.0% of 557 | 88.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
