# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A3_geometry_s4026 | 148 (23) | 0.912 (0.86–0.96) | 22/23 = 0.957 (0.85–1.00) | 113/125 = 0.904 (0.84–0.96) | 0.647 | 0.772 | 0.967 (0.938–0.995) | 0.490 (0.408–0.597) | 0.351 | 112 | 13/23 |
