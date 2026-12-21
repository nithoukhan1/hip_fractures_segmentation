# S12_medsiglip: summary

Network `cls:medsiglip_448`, input 448 x 448, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 212.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.7971

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.975 | 0.972 ± 0.002 | 0.973 | 0.981 |
| Fracture sensitivity | 0.899 | 0.895 ± 0.008 | 0.903 |  |
| Fracture specificity | 0.950 | 0.935 ± 0.025 | 0.938 |  |
| 6-class accuracy (%) | 79.4 | 73.1 ± 2.9 | 75.7 | 86.2 |
| 6-class macro-F1 | 0.686 | 0.646 ± 0.041 | 0.666 |  |
| Garden I-II recall | 0.246 | 0.275 ± 0.034 | 0.312 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.975 | 0.972 ± 0.002 | 0.973 | 0.981 |
| Fracture sensitivity | 0.929 | 0.914 ± 0.010 | 0.917 |  |
| Fracture specificity | 0.906 | 0.908 ± 0.029 | 0.923 |  |
| 6-class accuracy (%) | 79.2 | 73.2 ± 2.8 | 75.7 | 86.2 |
| 6-class macro-F1 | 0.698 | 0.652 ± 0.039 | 0.667 |  |
| Garden I-II recall | 0.316 | 0.300 ± 0.028 | 0.312 |  |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
