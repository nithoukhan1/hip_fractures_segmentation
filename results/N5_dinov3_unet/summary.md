# N5_dinov3_unet: summary

Network `m0:convnext_tiny.dinov3_lvd1689m`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 142.9 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.7146

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.980 | 0.992 ± 0.003 | 0.997 | 0.981 |
| Fracture sensitivity | 0.947 | 0.952 ± 0.020 | 0.938 |  |
| Fracture specificity | 0.975 | 0.954 ± 0.029 | 0.985 |  |
| 6-class accuracy (%) | 84.1 | 82.3 ± 2.4 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.760 | 0.736 ± 0.043 | 0.762 |  |
| Garden I-II recall | 0.491 | 0.450 ± 0.103 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.751 | 0.696 ± 0.015 | 0.700 |  |
| Dice, detected fractures only | 0.793 | 0.732 ± 0.008 | 0.747 | 0.77 |
| NSD at 10 px, fractured femurs | 0.221 | 0.174 ± 0.006 | 0.182 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.980 | 0.992 ± 0.003 | 0.997 | 0.981 |
| Fracture sensitivity | 0.951 | 0.956 ± 0.018 | 0.959 |  |
| Fracture specificity | 0.970 | 0.948 ± 0.030 | 0.969 |  |
| 6-class accuracy (%) | 84.1 | 82.1 ± 2.4 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.762 | 0.734 ± 0.041 | 0.765 |  |
| Garden I-II recall | 0.491 | 0.450 ± 0.103 | 0.438 |  |
| Dice, fractured femurs (missed = 0) | 0.753 | 0.697 ± 0.014 | 0.708 |  |
| Dice, detected fractures only | 0.791 | 0.729 ± 0.009 | 0.738 | 0.77 |
| NSD at 10 px, fractured femurs | 0.221 | 0.174 ± 0.006 | 0.184 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 84.1 | 0.760 | 0.491 | | | 85.2 |
| deletion | 41.2 | 0.233 | 0.263 | -0.645 | 88.7% of 523 | 33.3 |
| deletion control | 83.0 | 0.747 | 0.491 | -0.010 | 3.8% of 523 | 83.8 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
