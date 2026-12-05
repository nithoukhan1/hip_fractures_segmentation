# N4_wst_full: summary

Network `wst:convnext_tiny.fb_in22k_ft_in1k:full`, input 1536 x 1024, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. Weak-Spot-Targeted Fracture Network full (Analysis/16 section 9.3): modules on geom, zoom, smooth, gate; crop 640 -> 512, grade smoothing 0.1, member weights 0.5; teacher forcing over 30 epochs. Member-alone rows use their own out-of-fold thresholds.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 226.1 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.2675

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.984 | 0.985 ± 0.007 | 0.996 | 0.981 |
| Fracture sensitivity | 0.962 | 0.959 ± 0.013 | 0.959 |  |
| Fracture specificity | 0.992 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 87.8 | 86.0 ± 1.1 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.817 | 0.788 ± 0.015 | 0.776 |  |
| Garden I-II recall | 0.596 | 0.287 ± 0.084 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.761 | 0.709 ± 0.011 | 0.718 |  |
| Dice, detected fractures only | 0.792 | 0.740 ± 0.007 | 0.749 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.188 ± 0.004 | 0.202 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.984 | 0.985 ± 0.007 | 0.996 | 0.981 |
| Fracture sensitivity | 0.921 | 0.921 ± 0.013 | 0.917 |  |
| Fracture specificity | 0.994 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 86.7 | 84.9 ± 1.7 | 83.8 | 86.2 |
| 6-class macro-F1 | 0.800 | 0.762 ± 0.029 | 0.742 |  |
| Garden I-II recall | 0.474 | 0.200 ± 0.052 | 0.125 |  |
| Dice, fractured femurs (missed = 0) | 0.740 | 0.690 ± 0.011 | 0.696 |  |
| Dice, detected fractures only | 0.804 | 0.749 ± 0.006 | 0.759 | 0.77 |
| NSD at 10 px, fractured femurs | 0.227 | 0.181 ± 0.004 | 0.195 |  |

## Interpretability tests (Weak-Spot-Targeted Fracture Network, Analysis/16), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.8 | 0.817 | 0.596 | | | 85.2 |
| oracle | 88.6 | 0.826 | 0.579 | 0.004 | 1.1% of 556 | 86.7 |
| deletion | 58.4 | 0.280 | 0.000 | -0.300 | 57.7% of 556 | 51.0 |
| deletion control | 87.8 | 0.815 | 0.596 | -0.003 | 0.9% of 556 | 86.2 |
| member whole | 88.1 | 0.819 | 0.632 | 0.235 | 2.0% of 557 | 86.7 |
| member zoom | 86.4 | 0.788 | 0.526 | 0.221 | 3.9% of 557 | 85.7 |

Pointing game of the zoom crop (fractured femurs: the window holds the centroid of the released mask): OOF 0.993 (mean share of the mask inside 0.984, n = 680); test (fold models) 0.996 (mean share of the mask inside 0.978, n = 725).

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
