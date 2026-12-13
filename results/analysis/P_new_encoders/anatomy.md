# New encoders: where the errors are (out of fold, seed 2026)

| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch (mean of 5 folds) | Hardest femurs right (of 62) | Training minutes per fold | Peak GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| MaskGeo-Net on Swin-Base | 0.808 | 132 | 23 (13 / 10) | 40 | 69 | 5 | 0.0060 | 5 | 132 | 9.3 |
| MaskGeo-Net on MambaVision-Tiny | 0.786 | 152 | 37 (27 / 10) | 43 | 72 | 11 | 0.0184 | 4 | 59 | 11.6 |
| MaskGeo-Net on ConvNeXt-Tiny (as filed) | 0.838 | 116 | 23 (13 / 10) | 33 | 60 | 1 | 0.0007 | 0 | 47 | 11.3 |
| Backbone ConvNeXt U-Net (as filed) | 0.825 | 121 | 22 (19 / 3) | 34 | 65 | 4 | 0.0016 | 0 | 45 | 11.2 |
