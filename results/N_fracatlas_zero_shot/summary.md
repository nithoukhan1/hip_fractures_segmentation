# FracAtlas external test, zero-shot

Every model as trained on HUSJA-UA: the ensemble of its 5 fold models and its own HUSJA-UA out-of-fold threshold; nothing fitted on FracAtlas (`scripts/eval_fracatlas.py`, Analysis/11 section 8). Fractured hips are the positive class. Dice and IoU: fractured hips, a missed fracture counts 0. HD95 in pixels of the 1024 × 1536 crop, over the fractures called. Pointing game: the peak of the probability map (YOLO: the centre of its mask) inside the released outline. 95% intervals: bootstrap over patient groups (images with file numbers within 2 of each other count as one patient) for accuracy, sensitivity, specificity and Dice; DeLong for the AUC.

| Model | Hips (fractured) | Accuracy | Sensitivity | Specificity | Precision | F1 | Fracture AUC | Dice | IoU | HD95, px | Pointing game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A6_slgnet | 148 (23) | 0.405 (0.30–0.51) | 23/23 = 1.000 (1.00–1.00) | 37/125 = 0.296 (0.21–0.39) | 0.207 | 0.343 | 0.967 (0.926–1.000) | 0.494 (0.437–0.586) | 0.349 | 116 | 17/23 |
| S01_yolov8s_seg_1024 | 148 (23) | 0.595 (0.50–0.69) | 23/23 = 1.000 (1.00–1.00) | 65/125 = 0.520 (0.43–0.61) | 0.277 | 0.434 | 0.922 (0.873–0.972) | 0.471 (0.404–0.588) | 0.328 | 142 | 17/23 |
| S03_yolo11s_seg_1024 | 148 (23) | 0.561 (0.46–0.65) | 22/23 = 0.957 (0.85–1.00) | 61/125 = 0.488 (0.40–0.58) | 0.256 | 0.404 | 0.886 (0.816–0.957) | 0.474 (0.407–0.590) | 0.329 | 127 | 17/23 |
| S04_densenet121 | 148 (23) | 0.655 (0.56–0.75) | 22/23 = 0.957 (0.85–1.00) | 75/125 = 0.600 (0.50–0.70) | 0.306 | 0.463 | 0.956 (0.913–0.999) | – | – | – | – |
| S05_efficientnet_b4 | 148 (23) | 0.777 (0.70–0.85) | 22/23 = 0.957 (0.85–1.00) | 93/125 = 0.744 (0.66–0.82) | 0.407 | 0.571 | 0.959 (0.904–1.000) | – | – | – | – |
| S06_convnext_tiny | 148 (23) | 0.635 (0.54–0.72) | 22/23 = 0.957 (0.85–1.00) | 72/125 = 0.576 (0.48–0.67) | 0.293 | 0.449 | 0.956 (0.909–1.000) | – | – | – | – |
| S07_unet_r34 | 148 (23) | 0.932 (0.88–0.98) | 19/23 = 0.826 (0.56–1.00) | 119/125 = 0.952 (0.91–0.99) | 0.760 | 0.792 | 0.964 (0.932–0.996) | 0.441 (0.315–0.531) | 0.314 | 111 | 13/23 |
| S08_deeplabv3p_r34 | 148 (23) | 0.932 (0.88–0.98) | 18/23 = 0.783 (0.50–0.97) | 120/125 = 0.960 (0.91–0.99) | 0.783 | 0.783 | 0.969 (0.944–0.994) | 0.454 (0.324–0.549) | 0.334 | 100 | 19/23 |
| S09_segformer_b2 | 148 (23) | 0.905 (0.85–0.95) | 22/23 = 0.957 (0.85–1.00) | 112/125 = 0.896 (0.84–0.95) | 0.629 | 0.759 | 0.967 (0.941–0.994) | 0.518 (0.460–0.625) | 0.377 | 110 | 19/23 |
| S10_m0_convnext_unet | 148 (23) | 0.635 (0.54–0.72) | 23/23 = 1.000 (1.00–1.00) | 71/125 = 0.568 (0.47–0.67) | 0.299 | 0.460 | 0.972 (0.943–1.000) | 0.485 (0.401–0.608) | 0.347 | 121 | 16/23 |
