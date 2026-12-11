# S09_segformer_plainhead: summary

Network `slg:mit_b2:A1`, input 768 x 512, 60 epochs, batch 16 (micro-batch 8 x 2), lr 0.0002, final weights. SLG-Net A1: teacher forcing over 30 epochs, region pooling at 1/32.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 165.8 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.0588

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.968 | 0.975 ± 0.006 | 0.993 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.008 | 0.985 |  |
| 6-class accuracy (%) | 86.8 | 85.4 ± 1.8 | 87.1 | 86.2 |
| 6-class macro-F1 | 0.805 | 0.757 ± 0.030 | 0.790 |  |
| Garden I-II recall | 0.579 | 0.312 ± 0.088 | 0.312 |  |
| Dice, fractured femurs (missed = 0) | 0.764 | 0.721 ± 0.004 | 0.737 |  |
| Dice, detected fractures only | 0.790 | 0.739 ± 0.005 | 0.742 | 0.77 |
| NSD at 10 px, fractured femurs | 0.230 | 0.184 ± 0.005 | 0.188 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.994 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.956 | 0.960 ± 0.020 | 0.952 |  |
| Fracture specificity | 0.989 | 0.997 ± 0.007 | 1.000 |  |
| 6-class accuracy (%) | 86.5 | 85.0 ± 2.6 | 85.7 | 86.2 |
| 6-class macro-F1 | 0.803 | 0.752 ± 0.039 | 0.760 |  |
| Garden I-II recall | 0.579 | 0.300 ± 0.093 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.761 | 0.713 ± 0.013 | 0.716 |  |
| Dice, detected fractures only | 0.796 | 0.742 ± 0.005 | 0.752 | 0.77 |
| NSD at 10 px, fractured femurs | 0.229 | 0.182 ± 0.005 | 0.183 |  |

## Interpretability tests (SLG-Net, Analysis/06 §5), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 86.8 | 0.805 | 0.579 | | | 87.1 |
| deletion | 47.5 | 0.310 | 0.298 | -0.635 | 78.5% of 548 | 50.0 |
| deletion control | 87.2 | 0.816 | 0.596 | -0.002 | 0.2% of 548 | 87.6 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
