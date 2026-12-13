# A3_swinb: summary

Network `slg:swin_base_patch4_window12_384.ms_in22k_ft_in1k:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 4 x 4), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 405.6 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0046

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.996 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.981 | 0.985 ± 0.009 | 0.993 |  |
| Fracture specificity | 0.972 | 0.969 ± 0.015 | 0.938 |  |
| 6-class accuracy (%) | 87.3 | 85.0 ± 1.7 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.808 | 0.788 ± 0.026 | 0.815 |  |
| Garden I-II recall | 0.614 | 0.362 ± 0.093 | 0.438 |  |
| Dice, fractured femurs (missed = 0) | 0.778 | 0.724 ± 0.007 | 0.732 |  |
| Dice, detected fractures only | 0.793 | 0.735 ± 0.004 | 0.738 | 0.77 |
| NSD at 10 px, fractured femurs | 0.241 | 0.187 ± 0.004 | 0.189 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.997 | 0.996 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.962 | 0.972 ± 0.007 | 0.972 |  |
| Fracture specificity | 0.981 | 0.982 ± 0.013 | 0.985 |  |
| 6-class accuracy (%) | 86.9 | 84.9 ± 1.5 | 87.6 | 86.2 |
| 6-class macro-F1 | 0.801 | 0.786 ± 0.024 | 0.812 |  |
| Garden I-II recall | 0.579 | 0.362 ± 0.093 | 0.375 |  |
| Dice, fractured femurs (missed = 0) | 0.771 | 0.720 ± 0.006 | 0.725 |  |
| Dice, detected fractures only | 0.802 | 0.740 ± 0.005 | 0.746 | 0.77 |
| NSD at 10 px, fractured femurs | 0.240 | 0.186 ± 0.004 | 0.187 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.3 | 0.808 | 0.614 | | | 87.1 |
| oracle | 88.5 | 0.825 | 0.632 | 0.006 | 1.1% of 558 | 89.5 |
| deletion | 57.0 | 0.385 | 0.158 | -0.509 | 61.5% of 558 | 50.5 |
| deletion control | 87.2 | 0.802 | 0.579 | -0.006 | 1.8% of 558 | 87.6 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
