# S10_m0_convnext_unet_s3026: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 151.4 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.1147

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.997 ± 0.003 | 0.998 | 0.981 |
| Fracture sensitivity | 0.966 | 0.968 ± 0.013 | 0.986 |  |
| Fracture specificity | 0.994 | 0.985 ± 0.015 | 0.954 |  |
| 6-class accuracy (%) | 88.0 | 84.6 ± 1.2 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.822 | 0.758 ± 0.029 | 0.770 |  |
| Garden I-II recall | 0.596 | 0.263 ± 0.052 | 0.188 |  |
| Dice, fractured femurs (missed = 0) | 0.777 | 0.724 ± 0.007 | 0.741 |  |
| Dice, detected fractures only | 0.805 | 0.748 ± 0.004 | 0.751 | 0.77 |
| NSD at 10 px, fractured femurs | 0.250 | 0.189 ± 0.003 | 0.197 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.997 ± 0.003 | 0.998 | 0.981 |
| Fracture sensitivity | 0.962 | 0.966 ± 0.013 | 0.979 |  |
| Fracture specificity | 0.994 | 0.988 ± 0.013 | 1.000 |  |
| 6-class accuracy (%) | 87.8 | 84.6 ± 0.9 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.817 | 0.758 ± 0.027 | 0.780 |  |
| Garden I-II recall | 0.561 | 0.263 ± 0.052 | 0.188 |  |
| Dice, fractured femurs (missed = 0) | 0.775 | 0.723 ± 0.007 | 0.736 |  |
| Dice, detected fractures only | 0.806 | 0.749 ± 0.004 | 0.752 | 0.77 |
| NSD at 10 px, fractured femurs | 0.249 | 0.189 ± 0.004 | 0.195 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 88.0 | 0.822 | 0.596 | | | 85.7 |
| deletion | 59.6 | 0.392 | 0.140 | -0.446 | 54.9% of 557 | 52.9 |
| deletion control | 87.8 | 0.820 | 0.596 | -0.001 | 0.9% of 557 | 84.8 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
