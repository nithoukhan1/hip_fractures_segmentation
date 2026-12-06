# N5_pdn_full: summary

Network `pdn:convnext_tiny.dinov3_lvd1689m:mit_b2`, input 768 x 512, 60 epochs, batch 16 (micro-batch 4 x 4), lr 0.0002, final weights. Peer-Distilled Fracture Network (Analysis/17 section 9.3): main ConvNeXt U-Net convnext_tiny.dinov3_lvd1689m trained with a SegFormer mit_b2 peer by mutual distillation (temperature 2, weight 1, ramp over 10 epochs); the decision uses the main network alone. Peer and pair rows use their own out-of-fold thresholds and the main network's mask.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 320.5 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.3684

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.984 | 0.990 ± 0.003 | 0.996 | 0.981 |
| Fracture sensitivity | 0.965 | 0.952 ± 0.005 | 0.972 |  |
| Fracture specificity | 0.953 | 0.966 ± 0.020 | 0.954 |  |
| 6-class accuracy (%) | 84.6 | 84.5 ± 1.8 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.755 | 0.749 ± 0.042 | 0.802 |  |
| Garden I-II recall | 0.526 | 0.388 ± 0.052 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.761 | 0.706 ± 0.003 | 0.712 |  |
| Dice, detected fractures only | 0.789 | 0.742 ± 0.006 | 0.732 | 0.77 |
| NSD at 10 px, fractured femurs | 0.225 | 0.177 ± 0.004 | 0.184 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.984 | 0.990 ± 0.003 | 0.996 | 0.981 |
| Fracture sensitivity | 0.959 | 0.952 ± 0.005 | 0.952 |  |
| Fracture specificity | 0.953 | 0.966 ± 0.020 | 0.985 |  |
| 6-class accuracy (%) | 84.5 | 84.5 ± 1.8 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.754 | 0.749 ± 0.042 | 0.778 |  |
| Garden I-II recall | 0.509 | 0.388 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.759 | 0.706 ± 0.003 | 0.708 |  |
| Dice, detected fractures only | 0.791 | 0.742 ± 0.006 | 0.744 | 0.77 |
| NSD at 10 px, fractured femurs | 0.225 | 0.177 ± 0.004 | 0.181 |  |

## Interpretability tests (Peer-Distilled Fracture Network, Analysis/17), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 84.6 | 0.755 | 0.526 | | | 86.7 |
| deletion | 39.0 | 0.195 | 0.228 | -0.695 | 92.0% of 536 | 35.7 |
| deletion control | 83.5 | 0.743 | 0.491 | -0.011 | 3.2% of 536 | 87.6 |
| member peer | 86.9 | 0.794 | 0.596 | 0.021 | 6.9% of 536 | 88.1 |
| member pair | 86.6 | 0.788 | 0.561 | 0.010 | 2.8% of 535 | 86.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
