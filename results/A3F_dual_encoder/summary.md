# A3F_dual_encoder: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3F`, input 768 x 512, 60 epochs, batch 16 (micro-batch 2 x 8), lr 0.0002, final weights. SLG-Net A3F: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 308.2 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.2589

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.968 | 0.974 ± 0.010 | 0.993 |  |
| Fracture specificity | 0.992 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 87.2 | 85.9 ± 1.2 | 88.1 | 86.2 |
| 6-class macro-F1 | 0.793 | 0.786 ± 0.022 | 0.818 |  |
| Garden I-II recall | 0.474 | 0.325 ± 0.081 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.725 ± 0.010 | 0.741 |  |
| Dice, detected fractures only | 0.793 | 0.744 ± 0.005 | 0.746 | 0.77 |
| NSD at 10 px, fractured femurs | 0.242 | 0.195 ± 0.006 | 0.207 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.963 | 0.964 ± 0.009 | 0.972 |  |
| Fracture specificity | 0.992 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 87.1 | 85.6 ± 1.3 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.794 | 0.780 ± 0.023 | 0.811 |  |
| Garden I-II recall | 0.474 | 0.312 ± 0.062 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.721 ± 0.009 | 0.734 |  |
| Dice, detected fractures only | 0.796 | 0.748 ± 0.004 | 0.755 | 0.77 |
| NSD at 10 px, fractured femurs | 0.241 | 0.194 ± 0.006 | 0.205 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.2 | 0.793 | 0.474 | | | 88.1 |
| oracle | 88.8 | 0.817 | 0.509 | 0.008 | 0.4% of 549 | 87.6 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
