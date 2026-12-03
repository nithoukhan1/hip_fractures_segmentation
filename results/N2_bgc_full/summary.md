# N2_bgc_full: summary

Network `bgc:convnext_tiny.fb_in22k_ft_in1k:full`, input 768 x 512, 60 epochs, batch 16 (micro-batch 4 x 4), lr 0.0002, final weights. Boundary-Guided Consensus Network full: freq, edge, sdm, consensus, couple; settings {'band': 12, 'tau': 4.0, 'sdm_clip': 32, 'edge_half': 2, 'ema_decay': 0.995, 'onset': 0.4, 'conf_hi': 0.8, 'cons_scale': 0.75, 'w_aux_seg': 0.5, 'w_bnd': 0.5, 'w_sdm': 1.0, 'w_bdou': 0.5, 'w_cons': 1.0, 'edge_levels': 4, 'freq_levels': 3}.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 485.2 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0010

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.982 | 0.989 ± 0.004 | 1.000 |  |
| Fracture specificity | 0.983 | 0.966 ± 0.013 | 0.954 |  |
| 6-class accuracy (%) | 88.5 | 85.3 ± 1.7 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.833 | 0.773 ± 0.027 | 0.768 |  |
| Garden I-II recall | 0.614 | 0.325 ± 0.052 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.781 | 0.724 ± 0.002 | 0.728 |  |
| Dice, detected fractures only | 0.795 | 0.732 ± 0.004 | 0.728 | 0.77 |
| NSD at 10 px, fractured femurs | 0.250 | 0.188 ± 0.005 | 0.192 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.996 | 0.999 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.959 | 0.956 ± 0.009 | 0.952 |  |
| Fracture specificity | 0.992 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 87.9 | 84.6 ± 1.8 | 83.8 | 86.2 |
| 6-class macro-F1 | 0.822 | 0.753 ± 0.031 | 0.725 |  |
| Garden I-II recall | 0.579 | 0.250 ± 0.062 | 0.188 |  |
| Dice, fractured femurs (missed = 0) | 0.774 | 0.716 ± 0.004 | 0.720 |  |
| Dice, detected fractures only | 0.807 | 0.750 ± 0.003 | 0.757 | 0.77 |
| NSD at 10 px, fractured femurs | 0.249 | 0.187 ± 0.005 | 0.190 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.5 | 0.833 | 0.614 | | | 85.2 |
| deletion | 64.2 | 0.472 | 0.211 | -0.537 | 48.6% of 566 | 54.8 |
| deletion control | 88.4 | 0.833 | 0.649 | -0.004 | 1.4% of 566 | 85.2 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
