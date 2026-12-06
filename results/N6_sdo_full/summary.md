# N6_sdo_full: summary

Network `sdo:convnext_tiny.fb_in22k_ft_in1k:full`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. Self-Distilled, Outline-Debiased ConvNeXt U-Net full (Analysis/18 section 8): the ConvNeXt U-Net with progressive self-distillation of the class head (final weight 0.8) and outline-conflict class-loss weights (1 + 1); decision rule unchanged.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 149.4 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0446

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.975 | 0.977 ± 0.004 | 0.986 |  |
| Fracture specificity | 0.986 | 0.991 ± 0.014 | 0.954 |  |
| 6-class accuracy (%) | 87.6 | 85.4 ± 1.5 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.809 | 0.765 ± 0.027 | 0.780 |  |
| Garden I-II recall | 0.544 | 0.237 ± 0.028 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.774 | 0.727 ± 0.005 | 0.736 |  |
| Dice, detected fractures only | 0.793 | 0.744 ± 0.004 | 0.746 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.191 ± 0.004 | 0.195 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.960 | 0.972 ± 0.007 | 0.979 |  |
| Fracture specificity | 0.989 | 0.994 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 87.2 | 85.3 ± 1.6 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.803 | 0.764 ± 0.028 | 0.779 |  |
| Garden I-II recall | 0.526 | 0.237 ± 0.028 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.725 ± 0.006 | 0.734 |  |
| Dice, detected fractures only | 0.803 | 0.746 ± 0.003 | 0.750 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.191 ± 0.004 | 0.194 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.6 | 0.809 | 0.544 | | | 85.7 |
| deletion | 62.4 | 0.425 | 0.123 | -0.429 | 50.2% of 556 | 53.3 |
| deletion control | 87.2 | 0.805 | 0.544 | -0.009 | 1.3% of 556 | 86.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
