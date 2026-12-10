# Three-seed verdict (rule of Analysis/22 section 3.2; seed-matched backbone and SegFormer-B2)

Seeds of MaskGeo-Net: A3_geometry, A3_geometry_s3026, A3_geometry_s4026. Significant = Holm across the ten baselines, p < 0.05, in at least 2 of 3 seeds, with a positive mean difference.

| Baseline | Endpoint | Difference per seed | Holm p per seed | Mean difference | Verdict |
|---|---|---|---|---|---|
| YOLOv8s-seg 1024 (the article's method) | Macro-F1 | +0.093, +0.077, +0.082 | 0.002, 0.002, 0.002 | +0.084 | significantly better |
| YOLOv8s-seg 1024 (the article's method) | 6-class accuracy | +5.7 pts, +4.5 pts, +5.3 pts | 0.000, 0.000, 0.000 | +5.1 pts | significantly better |
| YOLOv8s-seg 1024 (the article's method) | Dice (all fractures) | +0.037, +0.034, +0.028 | 0.000, 0.000, 0.000 | +0.033 | reported (not a primary endpoint) |
| YOLOv8s-seg 640 | Macro-F1 | +0.086, +0.070, +0.076 | 0.002, 0.002, 0.002 | +0.077 | significantly better |
| YOLOv8s-seg 640 | 6-class accuracy | +6.2 pts, +5.1 pts, +5.8 pts | 0.000, 0.000, 0.000 | +5.7 pts | significantly better |
| YOLOv8s-seg 640 | Dice (all fractures) | +0.031, +0.027, +0.022 | 0.000, 0.000, 0.000 | +0.027 | reported (not a primary endpoint) |
| YOLO11s-seg 1024 | Macro-F1 | +0.118, +0.102, +0.108 | 0.002, 0.002, 0.002 | +0.110 | significantly better |
| YOLO11s-seg 1024 | 6-class accuracy | +6.7 pts, +5.6 pts, +6.3 pts | 0.000, 0.000, 0.000 | +6.2 pts | significantly better |
| YOLO11s-seg 1024 | Dice (all fractures) | +0.034, +0.031, +0.025 | 0.000, 0.000, 0.000 | +0.030 | reported (not a primary endpoint) |
| DenseNet-121 classifier | Macro-F1 | +0.035, +0.019, +0.025 | 0.052, 0.485, 0.298 | +0.026 | numerically higher, not significant |
| DenseNet-121 classifier | 6-class accuracy | +2.1 pts, +1.0 pts, +1.7 pts | 0.059, 0.866, 0.142 | +1.6 pts | numerically higher, not significant |
| EfficientNet-B4 classifier | Macro-F1 | +0.082, +0.066, +0.072 | 0.002, 0.002, 0.002 | +0.073 | significantly better |
| EfficientNet-B4 classifier | 6-class accuracy | +4.1 pts, +3.0 pts, +3.7 pts | 0.000, 0.025, 0.000 | +3.6 pts | significantly better |
| ConvNeXt-Tiny classifier | Macro-F1 | +0.054, +0.038, +0.043 | 0.002, 0.065, 0.017 | +0.045 | significantly better |
| ConvNeXt-Tiny classifier | 6-class accuracy | +2.5 pts, +1.3 pts, +2.1 pts | 0.016, 0.583, 0.048 | +2.0 pts | significantly better |
| ResNet-34 U-Net | Macro-F1 | +0.038, +0.021, +0.027 | 0.050, 0.485, 0.298 | +0.029 | numerically higher, not significant |
| ResNet-34 U-Net | 6-class accuracy | +2.6 pts, +1.4 pts, +2.2 pts | 0.016, 0.527, 0.048 | +2.1 pts | significantly better |
| ResNet-34 U-Net | Dice (all fractures) | +0.029, +0.026, +0.020 | 0.000, 0.000, 0.000 | +0.025 | reported (not a primary endpoint) |
| ResNet-34 DeepLabV3+ | Macro-F1 | +0.038, +0.022, +0.027 | 0.021, 0.485, 0.298 | +0.029 | numerically higher, not significant |
| ResNet-34 DeepLabV3+ | 6-class accuracy | +2.7 pts, +1.5 pts, +2.3 pts | 0.009, 0.483, 0.047 | +2.2 pts | significantly better |
| ResNet-34 DeepLabV3+ | Dice (all fractures) | +0.028, +0.025, +0.019 | 0.000, 0.000, 0.000 | +0.024 | reported (not a primary endpoint) |
| SegFormer-B2 (seed-matched, three seeds) | Macro-F1 | +0.020, +0.019, +0.011 | 0.386, 0.485, 0.854 | +0.017 | numerically higher, not significant |
| SegFormer-B2 (seed-matched, three seeds) | 6-class accuracy | +1.0 pts, +1.0 pts, +0.8 pts | 0.629, 0.866, 0.844 | +0.9 pts | comparable |
| SegFormer-B2 (seed-matched, three seeds) | Dice (all fractures) | +0.011, +0.008, -0.001 | 0.002, 0.021, 0.595 | +0.006 | reported (not a primary endpoint) |
| ConvNeXt U-Net, the backbone (seed-matched, three seeds) | Macro-F1 | +0.012, -0.001, +0.007 | 0.386, 0.956, 0.854 | +0.006 | comparable |
| ConvNeXt U-Net, the backbone (seed-matched, three seeds) | 6-class accuracy | +0.5 pts, -0.3 pts, +0.4 pts | 0.629, 0.866, 0.844 | +0.2 pts | comparable |
| ConvNeXt U-Net, the backbone (seed-matched, three seeds) | Dice (all fractures) | +0.000, -0.004, -0.012 | 0.321, 0.021, 0.054 | -0.005 | reported (not a primary endpoint) |
