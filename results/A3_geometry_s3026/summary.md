# A3_geometry_s3026: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 149.8 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0085

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.985 | 0.989 ± 0.004 | 0.993 |  |
| Fracture specificity | 0.970 | 0.982 ± 0.013 | 0.923 |  |
| 6-class accuracy (%) | 87.7 | 86.5 ± 1.4 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.821 | 0.788 ± 0.027 | 0.774 |  |
| Garden I-II recall | 0.649 | 0.325 ± 0.081 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.774 | 0.734 ± 0.004 | 0.742 |  |
| Dice, detected fractures only | 0.785 | 0.742 ± 0.005 | 0.747 | 0.77 |
| NSD at 10 px, fractured femurs | 0.246 | 0.204 ± 0.007 | 0.214 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.972 ± 0.008 | 0.979 |  |
| Fracture specificity | 0.981 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 87.2 | 86.1 ± 1.4 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.808 | 0.783 ± 0.025 | 0.789 |  |
| Garden I-II recall | 0.579 | 0.312 ± 0.077 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.728 ± 0.008 | 0.740 |  |
| Dice, detected fractures only | 0.795 | 0.749 ± 0.004 | 0.755 | 0.77 |
| NSD at 10 px, fractured femurs | 0.243 | 0.201 ± 0.008 | 0.214 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.7 | 0.821 | 0.649 | | | 84.8 |
| oracle | 89.5 | 0.834 | 0.614 | 0.006 | 0.7% of 563 | 88.6 |
| deletion | 51.3 | 0.266 | 0.053 | -0.630 | 70.9% of 563 | 48.1 |
| deletion control | 87.6 | 0.820 | 0.614 | 0.001 | 0.9% of 563 | 85.7 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
