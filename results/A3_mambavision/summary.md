# A3_mambavision: summary

Network `slg:mambavision_t:A3`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. SLG-Net A3: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 181.5 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.7984

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.991 | 0.997 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.960 | 0.970 ± 0.008 | 0.952 |  |
| Fracture specificity | 0.972 | 0.975 ± 0.023 | 1.000 |  |
| 6-class accuracy (%) | 85.4 | 85.0 ± 2.6 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.786 | 0.792 ± 0.028 | 0.790 |  |
| Garden I-II recall | 0.544 | 0.450 ± 0.093 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.756 | 0.711 ± 0.009 | 0.708 |  |
| Dice, detected fractures only | 0.788 | 0.733 ± 0.004 | 0.744 | 0.77 |
| NSD at 10 px, fractured femurs | 0.222 | 0.168 ± 0.006 | 0.166 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.991 | 0.997 ± 0.002 | 0.999 | 0.981 |
| Fracture sensitivity | 0.965 | 0.979 ± 0.012 | 0.986 |  |
| Fracture specificity | 0.959 | 0.969 ± 0.019 | 0.985 |  |
| 6-class accuracy (%) | 85.0 | 85.2 ± 2.3 | 86.2 | 86.2 |
| 6-class macro-F1 | 0.784 | 0.799 ± 0.028 | 0.810 |  |
| Garden I-II recall | 0.561 | 0.487 ± 0.081 | 0.500 |  |
| Dice, fractured femurs (missed = 0) | 0.757 | 0.715 ± 0.009 | 0.725 |  |
| Dice, detected fractures only | 0.784 | 0.730 ± 0.005 | 0.735 | 0.77 |
| NSD at 10 px, fractured femurs | 0.222 | 0.170 ± 0.006 | 0.170 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 85.4 | 0.786 | 0.544 | | | 84.8 |
| oracle | 86.6 | 0.795 | 0.491 | 0.009 | 2.4% of 538 | 84.3 |
| deletion | 42.8 | 0.244 | 0.105 | -0.624 | 86.1% of 538 | 36.2 |
| deletion control | 85.1 | 0.786 | 0.544 | -0.002 | 2.0% of 538 | 83.8 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
