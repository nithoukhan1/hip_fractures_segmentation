# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A3_geometry_s3026 | 148 (23) | 0.838 (0.77–0.90) | 23/23 = 1.000 (1.00–1.00) | 101/125 = 0.808 (0.73–0.88) | 0.489 | 0.657 | 0.976 (0.954–0.998) | 0.521 (0.428–0.646) | 0.376 | 112 | 16/23 |
