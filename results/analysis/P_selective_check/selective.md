# Selective prediction pre-check (out of fold, seed 2026)

AURC = area under the risk-coverage curve (lower is better). Macro-F1 on the most certain 90% and 80% of the 1,043 femurs. Hardest femurs = how many of the 62 hardest femurs are among the least certain 20%.

| Model | Confidence score | AURC | Macro-F1, 90% kept | Macro-F1, 80% kept | Hardest femurs in the least certain 20% |
|---|---|---|---|---|---|
| MaskGeo-Net | Highest class probability | 0.0346 | 0.869 | 0.886 | 22 of 62 |
| MaskGeo-Net | Margin of the two highest | 0.0339 | 0.873 | 0.884 | 22 of 62 |
| MaskGeo-Net | Negative entropy | 0.0347 | 0.868 | 0.886 | 22 of 62 |
| MaskGeo-Net | Seed agreement + highest probability | 0.0344 | 0.885 | 0.891 | 20 of 62 |
| MaskGeo-Net | Three-seed mean probability (deep ensemble) | 0.0313 | 0.877 | 0.907 | 21 of 62 |
| MaskGeo-Net | Learned error predictor (cross-fitted) | 0.0365 | 0.871 | 0.875 | 19 of 62 |
| MaskGeo-Net | Best possible (every error last) | 0.0065 | 0.979 | 1.000 | 62 of 62 |
| Backbone ConvNeXt U-Net | Highest class probability | 0.0349 | 0.862 | 0.870 | 23 of 62 |
| Backbone ConvNeXt U-Net | Margin of the two highest | 0.0352 | 0.860 | 0.870 | 23 of 62 |
| Backbone ConvNeXt U-Net | Negative entropy | 0.0347 | 0.860 | 0.870 | 23 of 62 |
| Backbone ConvNeXt U-Net | Seed agreement + highest probability | 0.0330 | 0.874 | 0.899 | 21 of 62 |
| Backbone ConvNeXt U-Net | Three-seed mean probability (deep ensemble) | 0.0285 | 0.864 | 0.900 | 19 of 62 |
| Backbone ConvNeXt U-Net | Learned error predictor (cross-fitted) | 0.0355 | 0.844 | 0.871 | 27 of 62 |
| Backbone ConvNeXt U-Net | Best possible (every error last) | 0.0071 | 0.965 | 1.000 | 62 of 62 |
