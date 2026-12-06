# N5_raddino_unet: summary

Network `vit:rad-dino`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. RAD-DINO U-Net (Analysis/17 section 9.3): ViT-B/14 foundation encoder at a quarter of the learning rate, input resized to the nearest multiple of 14, RAD-DINO normalisation, U-Net-style decoder.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 415.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.1669

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.993 ± 0.002 | 0.995 | 0.981 |
| Fracture sensitivity | 0.971 | 0.971 ± 0.006 | 1.000 |  |
| Fracture specificity | 0.983 | 0.948 ± 0.008 | 0.938 |  |
| 6-class accuracy (%) | 86.2 | 81.6 ± 1.1 | 82.4 | 86.2 |
| 6-class macro-F1 | 0.784 | 0.741 ± 0.015 | 0.756 |  |
| Garden I-II recall | 0.561 | 0.450 ± 0.052 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.758 | 0.709 ± 0.004 | 0.723 |  |
| Dice, detected fractures only | 0.781 | 0.730 ± 0.003 | 0.723 | 0.77 |
| NSD at 10 px, fractured femurs | 0.219 | 0.174 ± 0.008 | 0.181 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.993 ± 0.002 | 0.995 | 0.981 |
| Fracture sensitivity | 0.963 | 0.964 ± 0.012 | 0.959 |  |
| Fracture specificity | 0.983 | 0.954 ± 0.011 | 0.954 |  |
| 6-class accuracy (%) | 85.8 | 81.6 ± 1.4 | 81.4 | 86.2 |
| 6-class macro-F1 | 0.778 | 0.736 ± 0.022 | 0.723 |  |
| Garden I-II recall | 0.526 | 0.450 ± 0.052 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.754 | 0.706 ± 0.005 | 0.715 |  |
| Dice, detected fractures only | 0.783 | 0.733 ± 0.005 | 0.746 | 0.77 |
| NSD at 10 px, fractured femurs | 0.218 | 0.173 ± 0.009 | 0.178 |  |

## Interpretability tests (RAD-DINO U-Net, Analysis/17), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 86.2 | 0.784 | 0.561 | | | 82.4 |
| deletion | 59.6 | 0.417 | 0.123 | -0.413 | 55.2% of 542 | 52.4 |
| deletion control | 85.4 | 0.772 | 0.509 | -0.003 | 2.8% of 542 | 80.0 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
