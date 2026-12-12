# Loss run: where the errors are (out of fold, seed 2026)

| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch (mean of 5 folds) |
|---|---|---|---|---|---|---|---|
| MaskGeo-Net with the new loss | 0.836 | 118 | 26 (24 / 2) | 32 | 60 | 6 | 0.0029 |
| MaskGeo-Net as filed | 0.838 | 116 | 23 (13 / 10) | 33 | 60 | 1 | 0.0007 |
| Backbone with the new loss | 0.825 | 125 | 17 (10 / 7) | 37 | 71 | 3 | 0.0014 |
| Backbone as filed | 0.825 | 121 | 22 (19 / 3) | 34 | 65 | 4 | 0.0016 |
