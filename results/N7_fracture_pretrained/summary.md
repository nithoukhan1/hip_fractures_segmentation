# N7_fracture_pretrained: summary

Network `m0:convnext_tiny.fb_in22k_ft_in1k`, input 768 x 512, 60 epochs, batch 16 (micro-batch 16 x 1), lr 0.0002, final weights. Fracture-Pretrained ConvNeXt U-Net (Analysis/19): the ConvNeXt U-Net unchanged, every fold started from weights trained first on the GRAZPEDWRI-DX wrist fracture x-rays (5 epochs; held-out wrist fracture AUC 0.9906, box Dice 0.8307); only the class head's last layer starts fresh.
Folds completed [0, 1, 2, 3, 4], skipped [], failed []. Runtime 195.0 min on Tesla T4 x2.

## Fracture threshold fitted on the OOF predictions (Youden): 0.2319

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.963 | 0.957 ± 0.017 | 0.979 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.008 | 0.985 |  |
| 6-class accuracy (%) | 87.1 | 84.2 ± 1.9 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.810 | 0.754 ± 0.046 | 0.748 |  |
| Garden I-II recall | 0.561 | 0.325 ± 0.149 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.768 | 0.716 ± 0.010 | 0.732 |  |
| Dice, detected fractures only | 0.797 | 0.748 ± 0.007 | 0.747 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.190 ± 0.006 | 0.196 |  |

## Plain threshold 0.5 on the fracture probability

| Metric | OOF (n=1,043) | Test, fold models mean ± SD | Test, ensemble | Paper, final model YOLOv8s-seg @1024 (test) |
|---|---|---|---|---|
| Fracture AUC | 0.995 | 0.998 ± 0.001 | 0.999 | 0.981 |
| Fracture sensitivity | 0.954 | 0.952 ± 0.013 | 0.966 |  |
| Fracture specificity | 0.983 | 0.991 ± 0.008 | 1.000 |  |
| 6-class accuracy (%) | 86.7 | 84.0 ± 1.7 | 84.8 | 86.2 |
| 6-class macro-F1 | 0.804 | 0.751 ± 0.042 | 0.749 |  |
| Garden I-II recall | 0.526 | 0.312 ± 0.125 | 0.250 |  |
| Dice, fractured femurs (missed = 0) | 0.764 | 0.713 ± 0.008 | 0.727 |  |
| Dice, detected fractures only | 0.801 | 0.749 ± 0.006 | 0.753 | 0.77 |
| NSD at 10 px, fractured femurs | 0.233 | 0.189 ± 0.005 | 0.195 |  |

## Interpretability tests (M0, Analysis/06 §13), at the OOF threshold

| Mode | OOF 6-class accuracy (%) | OOF macro-F1 | OOF Garden I-II recall | Change of P(true class), fractured | Correct fractured femurs that become wrong | Test ensemble accuracy (%) |
|---|---|---|---|---|---|---|
| as used | 87.1 | 0.810 | 0.561 | | | 84.8 |
| deletion | 48.8 | 0.317 | 0.263 | -0.621 | 75.1% of 551 | 46.2 |
| deletion control | 86.4 | 0.805 | 0.579 | -0.010 | 2.2% of 551 | 85.7 |

Paper column: González et al. 2025 (Table 3; their final model's Dice is the mean over detected fractures, definition not stated). Their classifiers and YOLO models were trained on one split, ours on our 5 folds (one model per fold, final weights).
