# S09_segformer_b2_s4026: summary

Network `seg:Segformer:mit_b2`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 171.4 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.9920

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.992 | 0.996 ± 0.001 | 0.996 | 0.981 |
| Fracture sensitivity | 0.972 | 0.968 ± 0.009 | 0.938 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 87.7 | 85.8 ± 1.0 | 84.3 | 86.2 |
| 6-class macro-F1 | 0.816 | 0.787 ± 0.018 | 0.759 |  |
| Garden I-II recall | 0.614 | 0.362 ± 0.028 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.769 | 0.716 ± 0.011 | 0.708 |  |
| Dice, detected fractures only | 0.791 | 0.739 ± 0.008 | 0.755 | 0.77 |
| NSD at 10 px, fractured femurs | 0.234 | 0.187 ± 0.011 | 0.189 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.992 | 0.996 ± 0.001 | 0.996 | 0.981 |
| Fracture sensitivity | 0.981 | 0.989 ± 0.006 | 0.993 |  |
| Fracture specificity | 0.959 | 0.972 ± 0.033 | 1.000 |  |
| 6-class accuracy (%) | 87.1 | 85.7 ± 0.8 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.807 | 0.785 ± 0.011 | 0.778 |  |
| Garden I-II recall | 0.614 | 0.362 ± 0.028 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.770 | 0.720 ± 0.009 | 0.734 |  |
| Dice, detected fractures only | 0.785 | 0.728 ± 0.009 | 0.739 | 0.77 |
| NSD at 10 px, fractured femurs | 0.234 | 0.188 ± 0.011 | 0.201 |  |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
