# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S09_segformer_b2_s4026 | 148 (23) | 0.939 (0.89–0.98) | 21/23 = 0.913 (0.76–1.00) | 118/125 = 0.944 (0.89–0.98) | 0.750 | 0.824 | 0.970 (0.945–0.996) | 0.476 (0.434–0.542) | 0.340 | 115 | 20/23 |
