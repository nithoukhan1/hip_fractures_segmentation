# FracAtlas zero-shot table (Analysis/22 section 3.5)

148 hips of another hospital (23 fractured, 125 healthy). Each model as trained on HUSJA-UA (5 fold models averaged). Accuracy, sensitivity and specificity at its own HUSJA-UA threshold; sensitivity at specificity 0.90 = threshold-free summary (the cut that calls at most 10% of the healthy hips fractured). Dice: fractured hips, missed = 0. Ranked by AUC (ties: sensitivity at specificity 0.90); bold = best value of each column.

| Rank | Model | Accuracy | Sensitivity | Specificity | AUC (95% CI) | Sensitivity at specificity 0.90 | Dice |
|---|---|---|---|---|---|---|---|
| 1 | SegFormer-B2, seed 3026 | **0.939** | 0.870 | 0.952 | **0.981** (0.963–0.999) | **1.000 (23 of 23)** | 0.479 |
| 2 | MaskGeo-Net (proposed), seed 3026 | 0.838 | **1.000** | 0.808 | 0.976 (0.954–0.998) | 0.957 (22 of 23) | **0.521** |
| 3 | MaskGeo-Net (proposed), seed 2026 | 0.797 | **1.000** | 0.760 | 0.974 (0.949–0.998) | 0.957 (22 of 23) | 0.510 |
| 4 | ConvNeXt U-Net (the backbone), seed 2026 | 0.635 | **1.000** | 0.568 | 0.972 (0.943–1.000) | 0.957 (22 of 23) | 0.485 |
| 5 | SegFormer-B2, seed 4026 | **0.939** | 0.913 | 0.944 | 0.970 (0.945–0.996) | 0.957 (22 of 23) | 0.476 |
| 6 | ResNet-34 DeepLabV3+ | 0.932 | 0.783 | **0.960** | 0.969 (0.944–0.994) | 0.957 (22 of 23) | 0.454 |
| 7 | MaskGeo-Net (proposed), seed 4026 | 0.912 | 0.957 | 0.904 | 0.967 (0.938–0.995) | 0.957 (22 of 23) | 0.490 |
| 8 | Ablation: geometry without region pooling | 0.541 | **1.000** | 0.456 | 0.967 (0.934–1.000) | 0.957 (22 of 23) | 0.481 |
| 9 | SegFormer-B2, seed 2026 | 0.905 | 0.957 | 0.896 | 0.967 (0.941–0.994) | 0.957 (22 of 23) | 0.518 |
| 10 | Full first design (hierarchy, shared trunk, logit adjustment) | 0.405 | **1.000** | 0.296 | 0.967 (0.926–1.000) | 0.913 (21 of 23) | 0.494 |
| 11 | ConvNeXt U-Net (the backbone), seed 3026 | 0.791 | 0.957 | 0.760 | 0.964 (0.927–1.000) | 0.957 (22 of 23) | 0.484 |
| 12 | ResNet-34 U-Net | 0.932 | 0.826 | 0.952 | 0.964 (0.932–0.996) | 0.913 (21 of 23) | 0.441 |
| 13 | ConvNeXt U-Net (the backbone), seed 4026 | 0.723 | 0.957 | 0.680 | 0.963 (0.923–1.000) | 0.957 (22 of 23) | 0.480 |
| 14 | EfficientNet-B4 classifier | 0.777 | 0.957 | 0.744 | 0.959 (0.904–1.000) | 0.957 (22 of 23) | – |
| 15 | DenseNet-121 classifier | 0.655 | 0.957 | 0.600 | 0.956 (0.913–0.999) | 0.957 (22 of 23) | – |
| 16 | ConvNeXt-Tiny classifier | 0.635 | 0.957 | 0.576 | 0.956 (0.909–1.000) | 0.913 (21 of 23) | – |
| 17 | YOLOv8s-seg 1024 (the article's method) | 0.595 | **1.000** | 0.520 | 0.922 (0.873–0.972) | 0.696 (16 of 23) | 0.471 |
| 18 | YOLO11s-seg 1024 | 0.561 | 0.957 | 0.488 | 0.886 (0.816–0.957) | 0.652 (15 of 23) | 0.474 |
