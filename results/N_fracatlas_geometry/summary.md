# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A3_geometry | 148 (23) | 0.797 (0.71–0.88) | 23/23 = 1.000 (1.00–1.00) | 95/125 = 0.760 (0.66–0.86) | 0.434 | 0.605 | 0.974 (0.949–0.998) | 0.510 (0.421–0.624) | 0.365 | 108 | 15/23 |
