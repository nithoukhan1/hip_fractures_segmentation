# N2_bgc_train: summary

Network `bgc:convnext_tiny.fb_in22k_ft_in1k:train`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. Boundary-Guided Consensus Network train: sdm, consensus, couple; settings {'band': 12, 'tau': 4.0, 'sdm_clip': 32, 'edge_half': 2, 'ema_decay': 0.995, 'onset': 0.4, 'conf_hi': 0.8, 'cons_scale': 0.75, 'w_aux_seg': 0.5, 'w_bnd': 0.5, 'w_sdm': 1.0, 'w_bdou': 0.5, 'w_cons': 1.0, 'edge_levels': 4, 'freq_levels': 3}.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 285.0 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0008

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.002 | 1.000 | 0.981 |
| Fracture sensitivity | 0.976 | 0.985 ± 0.006 | 0.993 |  |
| Fracture specificity | 0.983 | 0.994 ± 0.008 | 0.985 |  |
| 6-class accuracy (%) | 87.9 | 86.2 ± 1.3 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.821 | 0.774 ± 0.023 | 0.787 |  |
| Garden I-II recall | 0.596 | 0.338 ± 0.071 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.776 | 0.735 ± 0.005 | 0.746 |  |
| Dice, detected fractures only | 0.795 | 0.746 ± 0.005 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.245 | 0.194 ± 0.007 | 0.204 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.002 | 1.000 | 0.981 |
| Fracture sensitivity | 0.949 | 0.966 ± 0.014 | 0.972 |  |
| Fracture specificity | 0.992 | 1.000 ± 0.000 | 1.000 |  |
| 6-class accuracy (%) | 86.9 | 85.4 ± 1.7 | 86.7 | 86.2 |
| 6-class macro-F1 | 0.803 | 0.765 ± 0.026 | 0.789 |  |
| Garden I-II recall | 0.526 | 0.325 ± 0.052 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.766 | 0.726 ± 0.008 | 0.736 |  |
| Dice, detected fractures only | 0.808 | 0.752 ± 0.004 | 0.757 | 0.77 |
| NSD at 10 px, fractured femurs | 0.242 | 0.191 ± 0.006 | 0.202 |  |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
