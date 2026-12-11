# FracAtlas: MaskGeo-Net head against its own backbone, seed-matched (Analysis/34)

148 hips (23 fractured, 125 healthy); each model as trained on HUSJA-UA, its own out-of-fold threshold. Holm across the four pairs. A check made after the runs.

| Trunk and seed | Accuracy, MaskGeo-Net / backbone | Specificity | Sensitivity | AUC | Only MaskGeo-Net right / only backbone right | McNemar p (Holm) | Healthy hips: McNemar p (Holm) | Patient-swap p (Holm) |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt U-Net, seed 2026 | **0.797** / 0.635 | 0.760 / 0.568 | 1.000 / 1.000 | 0.974 / 0.972 | 27 / 3 | 8.4e-06 (1.7e-05) | 8.4e-06 (1.7e-05) | 5e-05 (0.0002) |
| ConvNeXt U-Net, seed 3026 | **0.838** / 0.791 | 0.808 / 0.760 | 1.000 / 0.957 | 0.976 / 0.964 | 13 / 6 | 0.17 (0.17) | 0.24 (0.24) | 0.17 (0.17) |
| ConvNeXt U-Net, seed 4026 | **0.912** / 0.723 | 0.904 / 0.680 | 0.957 / 0.957 | 0.967 / 0.963 | 29 / 1 | 5.8e-08 (1.7e-07) | 5.8e-08 (1.7e-07) | 5e-05 (0.0002) |
| SegFormer-B2, seed 2026 | **0.939** / 0.723 | 0.944 / 0.680 | 0.913 / 0.957 | 0.974 / 0.968 | 33 / 1 | 4.1e-09 (1.6e-08) | 2.3e-10 (9.3e-10) | 5e-05 (0.0002) |
