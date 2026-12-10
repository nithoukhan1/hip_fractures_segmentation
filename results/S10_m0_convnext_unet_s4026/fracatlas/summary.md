# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S10_m0_convnext_unet_s4026 | 148 (23) | 0.723 (0.64–0.80) | 22/23 = 0.957 (0.85–1.00) | 85/125 = 0.680 (0.59–0.77) | 0.355 | 0.518 | 0.963 (0.923–1.000) | 0.480 (0.394–0.612) | 0.344 | 118 | 14/23 |
