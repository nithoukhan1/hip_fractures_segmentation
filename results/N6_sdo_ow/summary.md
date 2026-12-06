# N6_sdo_ow: summary

Network `sdo:convnext_tiny.fb_in22k_ft_in1k:ow`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. Self-Distilled, Outline-Debiased ConvNeXt U-Net ow (Analysis/18 section 8): the ConvNeXt U-Net with outline-conflict class-loss weights (1 + 1); decision rule unchanged.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 145.8 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0018

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.976 | 0.982 ± 0.008 | 0.993 |  |
| Fracture specificity | 0.986 | 0.978 ± 0.023 | 0.938 |  |
| 6-class accuracy (%) | 88.2 | 86.4 ± 1.0 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.817 | 0.787 ± 0.015 | 0.754 |  |
| Garden I-II recall | 0.579 | 0.338 ± 0.034 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.776 | 0.729 ± 0.003 | 0.739 |  |
| Dice, detected fractures only | 0.795 | 0.742 ± 0.006 | 0.744 | 0.77 |
| NSD at 10 px, fractured femurs | 0.247 | 0.191 ± 0.004 | 0.200 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.959 | 0.970 ± 0.004 | 0.972 |  |
| Fracture specificity | 0.992 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 87.6 | 86.3 ± 1.3 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.810 | 0.783 ± 0.021 | 0.755 |  |
| Garden I-II recall | 0.544 | 0.325 ± 0.028 | 0.188 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.725 ± 0.004 | 0.733 |  |
| Dice, detected fractures only | 0.804 | 0.748 ± 0.004 | 0.754 | 0.77 |
| NSD at 10 px, fractured femurs | 0.244 | 0.189 ± 0.003 | 0.197 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.2 | 0.817 | 0.579 | | | 84.8 |
| deletion | 65.2 | 0.498 | 0.246 | -0.463 | 47.0% of 562 | 54.8 |
| deletion control | 87.9 | 0.814 | 0.579 | -0.001 | 1.1% of 562 | 85.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
