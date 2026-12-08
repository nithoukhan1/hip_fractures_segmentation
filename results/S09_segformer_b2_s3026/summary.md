# S09_segformer_b2_s3026: summary

Network `seg:Segformer:mit_b2`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 167.5 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.9932

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.996 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.968 | 0.966 ± 0.011 | 0.945 |  |
| Fracture specificity | 0.981 | 0.988 ± 0.020 | 1.000 |  |
| 6-class accuracy (%) | 86.8 | 84.7 ± 2.3 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.802 | 0.767 ± 0.029 | 0.817 |  |
| Garden I-II recall | 0.526 | 0.350 ± 0.056 | 0.438 |  |
| Dice, fractured femurs (missed = 0) | 0.766 | 0.715 ± 0.007 | 0.715 |  |
| Dice, detected fractures only | 0.792 | 0.741 ± 0.007 | 0.757 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.187 ± 0.009 | 0.197 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.996 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.981 | 0.982 ± 0.006 | 0.986 |  |
| Fracture specificity | 0.959 | 0.963 ± 0.032 | 0.985 |  |
| 6-class accuracy (%) | 86.5 | 84.5 ± 2.2 | 88.6 | 86.2 |
| 6-class macro-F1 | 0.803 | 0.768 ± 0.024 | 0.826 |  |
| Garden I-II recall | 0.561 | 0.375 ± 0.077 | 0.438 |  |
| Dice, fractured femurs (missed = 0) | 0.768 | 0.719 ± 0.007 | 0.732 |  |
| Dice, detected fractures only | 0.783 | 0.732 ± 0.009 | 0.743 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.189 ± 0.009 | 0.201 |  |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
