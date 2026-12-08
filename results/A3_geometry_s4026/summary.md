# A3_geometry_s4026: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 142.8 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.4321

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.966 | 0.961 ± 0.006 | 0.966 |  |
| Fracture specificity | 0.992 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 88.5 | 87.0 ± 1.2 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.827 | 0.797 ± 0.024 | 0.792 |  |
| Garden I-II recall | 0.579 | 0.312 ± 0.077 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.768 | 0.722 ± 0.005 | 0.733 |  |
| Dice, detected fractures only | 0.795 | 0.751 ± 0.003 | 0.759 | 0.77 |
| NSD at 10 px, fractured femurs | 0.238 | 0.198 ± 0.010 | 0.204 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.998 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.960 ± 0.006 | 0.966 |  |
| Fracture specificity | 0.992 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 88.5 | 86.9 ± 1.2 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.827 | 0.796 ± 0.025 | 0.792 |  |
| Garden I-II recall | 0.579 | 0.312 ± 0.077 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.767 | 0.721 ± 0.005 | 0.733 |  |
| Dice, detected fractures only | 0.795 | 0.751 ± 0.004 | 0.759 | 0.77 |
| NSD at 10 px, fractured femurs | 0.238 | 0.198 ± 0.010 | 0.204 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.5 | 0.827 | 0.579 | | | 87.1 |
| oracle | 89.1 | 0.837 | 0.544 | 0.005 | 1.2% of 563 | 86.7 |
| deletion | 48.5 | 0.235 | 0.070 | -0.616 | 76.2% of 563 | 44.8 |
| deletion control | 88.0 | 0.827 | 0.579 | -0.007 | 1.1% of 563 | 87.1 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
