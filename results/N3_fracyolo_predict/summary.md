# N3_fracyolo_predict: summary

Model yolov8s-seg.pt, imgsz 1024, 100 epochs, batch 8, final weights (last.pt).
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 6.3 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.228954

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, YOLOv8-small at this image size (test, 6 runs) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.994 ± 0.001 | 0.998 | 0.986 |
| Fracture sensitivity | 0.965 | 0.961 ± 0.012 | 0.979 |  |
| Fracture specificity | 0.978 | 0.988 ± 0.020 | 0.985 |  |
| 6-class accuracy (%) | 84.2 | 85.0 ± 2.1 | 87.1 | 84.4 |
| 6-class macro-F1 | 0.724 | 0.762 ± 0.037 | 0.792 |  |
| Dice, fractured femurs (missed = 0) | 0.765 | 0.704 ± 0.010 | 0.727 |  |
| Dice, detected fractures only | 0.793 | 0.732 ± 0.006 | 0.743 | 0.761 |
| Garden I-II recall | 0.211 | 0.263 ± 0.120 | 0.250 |  |

## Ultralytics' default threshold 0.25 (probably the paper's setting; not reported there)

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, YOLOv8-small at this image size (test, 6 runs) |
|---|---|---|---|---|
| Fracture AUC | 0.993 | 0.994 ± 0.001 | 0.998 | 0.986 |
| Fracture sensitivity | 0.962 | 0.957 ± 0.015 | 0.979 |  |
| Fracture specificity | 0.981 | 0.991 ± 0.014 | 1.000 |  |
| 6-class accuracy (%) | 84.2 | 84.9 ± 1.7 | 87.6 | 84.4 |
| 6-class macro-F1 | 0.726 | 0.759 ± 0.031 | 0.796 |  |
| Dice, fractured femurs (missed = 0) | 0.763 | 0.702 ± 0.011 | 0.727 |  |
| Dice, detected fractures only | 0.793 | 0.733 ± 0.007 | 0.743 | 0.761 |
| Garden I-II recall | 0.211 | 0.250 ± 0.099 | 0.250 |  |

Paper column: González et al. 2025, YOLOv8-small grid, mean of 6 seeds on the test set (their Dice definition is not stated). Their final selected model (small, 1024) reports AUC 0.981, sensitivity 0.952, specificity 0.985, 6-class accuracy 86.19% and Dice 0.77.
Differences from the paper: one model per fold of our 5 folds instead of 6 seeds on one split; final weights instead of the best-validation-loss checkpoint; Ultralytics defaults of the pinned version.

## Secondary results from the same run (not the decision rule)

| Rule | OOF accuracy | OOF macro-F1 | OOF AUC | Test ensemble accuracy | Test ensemble macro-F1 |
|---|---|---|---|---|---|
| Head only | 0.829 | 0.679 | 0.994 | 0.848 | 0.742 |
| YOLO only (the article's rule) | 0.847 | 0.765 | 0.989 | 0.876 | 0.825 |
