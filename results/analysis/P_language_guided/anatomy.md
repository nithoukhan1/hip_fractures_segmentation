# Language-guided run: where the errors are (out of fold, seed 2026)

| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch (mean of 5 folds) | Hardest femurs right (of 62) | Training minutes per fold | Peak GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| MaskGeo-Net with the text head | 0.805 | 129 | 29 (23 / 6) | 35 | 65 | 6 | 0.1783 | 1 | 49 | 11.3 |
| MaskGeo-Net (as filed) | 0.838 | 116 | 23 (13 / 10) | 33 | 60 | 1 | 0.0007 | 0 | 47 | 11.3 |
| Backbone ConvNeXt U-Net (as filed) | 0.825 | 121 | 22 (19 / 3) | 34 | 65 | 4 | 0.0016 | 0 | 45 | 11.2 |
| Plain MedSigLIP classifier | 0.686 | 215 | 87 (69 / 18) | 56 | 72 | n/a (no mask) | 0.0874 | 9 | 70 | 4.2 |

## The text head against MaskGeo-Net as filed (same femurs)

- Femurs the text head gets right and MaskGeo-Net wrong: **18**
- Femurs the text head gets wrong and MaskGeo-Net right: **31**

| True class | Femurs | Fixed | Broken |
|---|---|---|---|
| No fracture | 363 | 7 | 3 |
| Garden I-II | 57 | 0 | 10 |
| Garden III-IV | 254 | 3 | 5 |
| Evans I-II | 134 | 4 | 6 |
| Evans III-V | 199 | 4 | 4 |
| Subtrochanteric | 36 | 0 | 3 |
