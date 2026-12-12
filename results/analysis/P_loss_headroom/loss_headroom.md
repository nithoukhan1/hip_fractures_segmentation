# Could a loss that moves the class boundaries lift MaskGeo-Net above its backbone? (no training)

Out of fold, 1,043 femurs, the filed predictions of three seeds of each model. 'Offsets fitted by nested cross-validation' = the best per-class shifts of the log-probabilities and the best fracture threshold for macro-F1, fitted on four folds and applied to the fifth: an optimistic stand-in for retraining with a class-balanced, focal, LDAM or logit-adjusted loss. 'Logit adjustment' = Menon et al. with tau 1, no fitting.

## Macro-F1

| Seed | Model | As trained | Logit adjustment | Offsets fitted by nested cross-validation | Garden I-II recall: as trained / fitted | Accuracy: as trained / fitted |
|---|---|---|---|---|---|---|
| 2026 | MaskGeo-Net | 0.838 | 0.838 | 0.824 | 0.684 / 0.649 | 88.9% / 88.3% |
| 2026 | Backbone | 0.825 | 0.822 | 0.815 | 0.544 / 0.544 | 88.4% / 87.6% |
| 3026 | MaskGeo-Net | 0.821 | 0.817 | 0.819 | 0.649 / 0.684 | 87.7% / 87.4% |
| 3026 | Backbone | 0.822 | 0.823 | 0.813 | 0.596 / 0.614 | 88.0% / 87.4% |
| 4026 | MaskGeo-Net | 0.827 | 0.825 | 0.805 | 0.579 / 0.596 | 88.5% / 87.2% |
| 4026 | Backbone | 0.820 | 0.816 | 0.811 | 0.614 / 0.614 | 88.1% / 87.4% |

## Paired tests (randomisation per x-ray)

| Seed | MaskGeo-Net with fitted offsets against the backbone as trained | against the backbone with fitted offsets |
|---|---|---|
| 2026 | -0.002 (p 0.891) | +0.009 (p 0.517) |
| 3026 | -0.003 (p 0.792) | +0.006 (p 0.642) |
| 4026 | -0.014 (p 0.238) | -0.006 (p 0.616) |

## Where the errors are (models as trained)

| Seed | Model | Errors | Fracture against no fracture | Wrong location | Wrong grade, right family (neck / pertrochanteric) | Errors that disagree with the model's own mask | Macro-F1 if all of those were fixed |
|---|---|---|---|---|---|---|---|
| 2026 | MaskGeo-Net | 116 | 23 | 33 | 60 (19 / 41) | 1 | 0.839 |
| 2026 | Backbone | 121 | 22 | 34 | 65 (23 / 42) | 4 | 0.833 |
| 3026 | MaskGeo-Net | 128 | 21 | 39 | 68 (23 / 45) | 0 | 0.821 |
| 3026 | Backbone | 125 | 25 | 40 | 60 (15 / 45) | 9 | 0.838 |
| 4026 | MaskGeo-Net | 120 | 26 | 37 | 57 (17 / 40) | 13 | 0.845 |
| 4026 | Backbone | 124 | 23 | 43 | 58 (19 / 39) | 4 | 0.825 |
