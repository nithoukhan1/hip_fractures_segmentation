# A3S_shape_encoder: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3S`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3S: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 149.5 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.6770

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.995 ± 0.003 | 0.998 | 0.981 |
| Fracture sensitivity | 0.969 | 0.967 ± 0.003 | 0.966 |  |
| Fracture specificity | 0.989 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 88.4 | 86.2 ± 1.4 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.820 | 0.788 ± 0.022 | 0.758 |  |
| Garden I-II recall | 0.544 | 0.362 ± 0.093 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.721 ± 0.005 | 0.731 |  |
| Dice, detected fractures only | 0.794 | 0.746 ± 0.004 | 0.757 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.197 ± 0.007 | 0.211 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.995 ± 0.003 | 0.998 | 0.981 |
| Fracture sensitivity | 0.969 | 0.970 ± 0.006 | 0.979 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 88.2 | 86.2 ± 1.3 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.818 | 0.788 ± 0.021 | 0.772 |  |
| Garden I-II recall | 0.544 | 0.362 ± 0.093 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.723 ± 0.005 | 0.735 |  |
| Dice, detected fractures only | 0.794 | 0.745 ± 0.004 | 0.750 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.197 ± 0.008 | 0.212 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.4 | 0.820 | 0.544 | | | 84.8 |
| oracle | 90.4 | 0.849 | 0.596 | 0.025 | 0.7% of 563 | 88.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
