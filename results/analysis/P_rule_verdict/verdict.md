# Evaluation rule of Analysis/22 section 3.2 applied to A3_geometry, A3_geometry_s3026, A3_geometry_s4026

Out of fold, 1,043 femurs. Difference = proposed model − baseline, per seed (seed 2026, 3026, 4026). p = Holm across the ten baselines within the seed. Significantly better = p < .05 in at least 2 of 3 seeds and mean difference > 0 (SegFormer-B2: also against its second seed).

| Baseline | Endpoint | Difference per seed | p (Holm) per seed | Seeds significant | Verdict |
|---|---|---|---|---|---|
| YOLOv8s-seg 1024 (the article's method) | Macro-F1 | +0.093, +0.077, +0.082 | 0.002, 0.002, 0.002 | 3 of 3 | significantly better |
| YOLOv8s-seg 1024 (the article's method) | 6-class accuracy | +0.057, +0.045, +0.053 | 0.000, 0.000, 0.000 | 3 of 3 | significantly better |
| YOLOv8s-seg 640 | Macro-F1 | +0.086, +0.070, +0.076 | 0.002, 0.002, 0.002 | 3 of 3 | significantly better |
| YOLOv8s-seg 640 | 6-class accuracy | +0.062, +0.051, +0.058 | 0.000, 0.000, 0.000 | 3 of 3 | significantly better |
| YOLO11s-seg 1024 | Macro-F1 | +0.118, +0.102, +0.108 | 0.002, 0.002, 0.002 | 3 of 3 | significantly better |
| YOLO11s-seg 1024 | 6-class accuracy | +0.067, +0.056, +0.063 | 0.000, 0.000, 0.000 | 3 of 3 | significantly better |
| DenseNet-121 classifier | Macro-F1 | +0.035, +0.019, +0.025 | 0.052, 0.531, 0.298 | 0 of 3 | numerically higher, not significant |
| DenseNet-121 classifier | 6-class accuracy | +0.021, +0.010, +0.017 | 0.059, 0.906, 0.142 | 0 of 3 | numerically higher, not significant |
| EfficientNet-B4 classifier | Macro-F1 | +0.082, +0.066, +0.072 | 0.002, 0.002, 0.002 | 3 of 3 | significantly better |
| EfficientNet-B4 classifier | 6-class accuracy | +0.041, +0.030, +0.037 | 0.000, 0.025, 0.000 | 3 of 3 | significantly better |
| ConvNeXt-Tiny classifier | Macro-F1 | +0.054, +0.038, +0.043 | 0.002, 0.065, 0.017 | 2 of 3 | significantly better |
| ConvNeXt-Tiny classifier | 6-class accuracy | +0.025, +0.013, +0.021 | 0.016, 0.583, 0.048 | 2 of 3 | significantly better |
| ResNet-34 U-Net | Macro-F1 | +0.038, +0.021, +0.027 | 0.050, 0.485, 0.298 | 1 of 3 | numerically higher, not significant |
| ResNet-34 U-Net | 6-class accuracy | +0.026, +0.014, +0.022 | 0.016, 0.527, 0.048 | 2 of 3 | significantly better |
| ResNet-34 DeepLabV3+ | Macro-F1 | +0.038, +0.022, +0.027 | 0.021, 0.485, 0.298 | 1 of 3 | numerically higher, not significant |
| ResNet-34 DeepLabV3+ | 6-class accuracy | +0.027, +0.015, +0.023 | 0.009, 0.483, 0.047 | 2 of 3 | significantly better |
| SegFormer-B2 | Macro-F1 | +0.020, +0.004, +0.010 | 0.386, 1.000, 1.000 | 0 of 3 | numerically higher, not significant |
| SegFormer-B2 | 6-class accuracy | +0.010, -0.002, +0.006 | 0.629, 0.914, 1.000 | 0 of 3 | comparable |
| ConvNeXt U-Net (the backbone) | Macro-F1 | +0.012, -0.004, +0.001 | 0.386, 1.000, 1.000 | 0 of 3 | comparable |
| ConvNeXt U-Net (the backbone) | 6-class accuracy | +0.005, -0.007, +0.001 | 0.629, 0.914, 1.000 | 0 of 3 | comparable |
