# A3_text: summary

Network `slg:convnext_tiny.fb_in22k_ft_in1k:A3T`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3T: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 153.7 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.7948

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.983 | 0.993 ± 0.008 | 0.999 | 0.981 |
| Fracture sensitivity | 0.966 | 0.978 ± 0.010 | 0.952 |  |
| Fracture specificity | 0.983 | 0.982 ± 0.013 | 1.000 |  |
| 6-class accuracy (%) | 87.6 | 85.2 ± 3.0 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.805 | 0.760 ± 0.049 | 0.744 |  |
| Garden I-II recall | 0.509 | 0.275 ± 0.084 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.726 ± 0.006 | 0.725 |  |
| Dice, detected fractures only | 0.798 | 0.742 ± 0.006 | 0.761 | 0.77 |
| NSD at 10 px, fractured femurs | 0.238 | 0.192 ± 0.004 | 0.197 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.983 | 0.993 ± 0.008 | 0.999 | 0.981 |
| Fracture sensitivity | 0.971 | 0.978 ± 0.010 | 0.979 |  |
| Fracture specificity | 0.975 | 0.978 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 87.3 | 85.1 ± 2.9 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.800 | 0.759 ± 0.048 | 0.761 |  |
| Garden I-II recall | 0.509 | 0.275 ± 0.084 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.772 | 0.726 ± 0.006 | 0.733 |  |
| Dice, detected fractures only | 0.795 | 0.742 ± 0.006 | 0.749 | 0.77 |
| NSD at 10 px, fractured femurs | 0.239 | 0.192 ± 0.004 | 0.201 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.6 | 0.805 | 0.509 | | | 84.8 |
| oracle | 88.9 | 0.825 | 0.561 | 0.008 | 0.5% of 557 | 84.8 |
| deletion | 50.2 | 0.289 | 0.070 | -0.436 | 72.7% of 557 | 38.1 |
| deletion control | 87.5 | 0.803 | 0.509 | -0.005 | 0.4% of 557 | 84.3 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
