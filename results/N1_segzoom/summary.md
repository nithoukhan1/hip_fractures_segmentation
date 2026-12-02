# N1_segzoom: summary

Network `zoom:convnext_tiny.fb_in22k_ft_in1k`, input 1536 x 1024, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. Segment-and-zoom: crop 640 x 640 input pixels around the predicted mask, resampled to 512 x 512; teacher forcing of the crop centre over 30 epochs.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 213.3 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0396

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.972 | 0.978 ± 0.009 | 0.986 |  |
| Fracture specificity | 0.986 | 0.997 ± 0.007 | 0.985 |  |
| 6-class accuracy (%) | 88.5 | 85.7 ± 1.5 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.833 | 0.777 ± 0.027 | 0.764 |  |
| Garden I-II recall | 0.579 | 0.350 ± 0.071 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.781 | 0.734 ± 0.002 | 0.743 |  |
| Dice, detected fractures only | 0.804 | 0.751 ± 0.006 | 0.754 | 0.77 |
| NSD at 10 px, fractured femurs | 0.247 | 0.193 ± 0.005 | 0.202 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.960 | 0.967 ± 0.012 | 0.972 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 88.2 | 85.0 ± 1.5 | 84.3 | 86.2 |
| 6-class macro-F1 | 0.829 | 0.768 ± 0.034 | 0.749 |  |
| Garden I-II recall | 0.561 | 0.338 ± 0.071 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.775 | 0.728 ± 0.004 | 0.735 |  |
| Dice, detected fractures only | 0.807 | 0.753 ± 0.006 | 0.756 | 0.77 |
| NSD at 10 px, fractured femurs | 0.244 | 0.191 ± 0.005 | 0.198 |  |

## Interpretability tests (segment-and-zoom network, Analysis/11), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.5 | 0.833 | 0.579 | | | 84.8 |
| oracle | 88.7 | 0.836 | 0.596 | 0.003 | 0.4% of 565 | 84.3 |
| deletion | 60.0 | 0.415 | 0.193 | -0.477 | 55.4% of 565 | 54.3 |
| deletion control | 88.3 | 0.830 | 0.596 | -0.000 | 0.7% of 565 | 86.7 |

Pointing game of the zoom crop (fractured femurs: the window holds the centroid of the released mask): OOF 1.000 (mean share of the mask inside 0.992, n = 680); test (fold models) 0.999 (mean share of the mask inside 0.985, n = 725).

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
