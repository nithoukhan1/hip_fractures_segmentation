# N6_sdo_sd: summary

Network `sdo:convnext_tiny.fb_in22k_ft_in1k:sd`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. Self-Distilled, Outline-Debiased ConvNeXt U-Net sd (Analysis/18 section 8): the ConvNeXt U-Net with progressive self-distillation of the class head (final weight 0.8); decision rule unchanged.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 137.6 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0179

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.003 | 0.999 | 0.981 |
| Fracture sensitivity | 0.975 | 0.975 ± 0.004 | 0.986 |  |
| Fracture specificity | 0.992 | 0.994 ± 0.008 | 0.969 |  |
| 6-class accuracy (%) | 87.9 | 85.0 ± 2.0 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.819 | 0.760 ± 0.024 | 0.767 |  |
| Garden I-II recall | 0.596 | 0.287 ± 0.034 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.776 | 0.726 ± 0.006 | 0.738 |  |
| Dice, detected fractures only | 0.796 | 0.745 ± 0.004 | 0.748 | 0.77 |
| NSD at 10 px, fractured femurs | 0.246 | 0.195 ± 0.007 | 0.202 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.003 | 0.999 | 0.981 |
| Fracture sensitivity | 0.959 | 0.961 ± 0.006 | 0.966 |  |
| Fracture specificity | 0.992 | 0.994 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 87.3 | 84.3 ± 2.1 | 85.2 | 86.2 |
| 6-class macro-F1 | 0.813 | 0.749 ± 0.026 | 0.758 |  |
| Garden I-II recall | 0.561 | 0.275 ± 0.034 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.772 | 0.721 ± 0.004 | 0.726 |  |
| Dice, detected fractures only | 0.805 | 0.750 ± 0.006 | 0.752 | 0.77 |
| NSD at 10 px, fractured femurs | 0.244 | 0.194 ± 0.006 | 0.198 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.9 | 0.819 | 0.596 | | | 85.2 |
| deletion | 61.5 | 0.422 | 0.263 | -0.471 | 54.9% of 557 | 55.7 |
| deletion control | 87.6 | 0.816 | 0.544 | -0.004 | 1.1% of 557 | 84.3 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
