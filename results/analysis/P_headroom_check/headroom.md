# How much room is left above the backbone (out of fold, 1,043 femurs)

Strong runs (out-of-fold macro-F1 >= 0.80): 38 of 49 five-fold runs.
Femurs wrong in at least 90% of strong runs: 62; right in every strong run: 736.

| Model | Macro-F1 | Errors | Systematic (>= 90% of runs wrong) | Shared (50-90%) | Model-specific (< 50%) | Ceiling: fix model-specific | Ceiling: fix all but systematic |
|---|---|---|---|---|---|---|---|
| MaskGeo-Net, seed 2026 | 0.838 | 116 | 62 | 35 | 19 | 0.865 | 0.917 |
| MaskGeo-Net, seed 3026 | 0.821 | 128 | 62 | 40 | 26 | 0.854 | 0.917 |
| MaskGeo-Net, seed 4026 | 0.827 | 120 | 61 | 44 | 15 | 0.853 | 0.920 |
| Backbone, seed 2026 | 0.825 | 121 | 62 | 40 | 19 | 0.856 | 0.917 |
| Backbone, seed 3026 | 0.822 | 125 | 62 | 39 | 24 | 0.858 | 0.918 |
| Backbone, seed 4026 | 0.820 | 124 | 62 | 41 | 21 | 0.853 | 0.917 |

Majority vote of the 38 strong runs: macro-F1 0.844. If every femur that at least one strong run gets right were right: 0.946.

## What the systematic errors are (true class -> class most runs give)

| Error | Femurs |
|---|---|
| Evans I-II -> Evans III-V | 12 |
| Evans III-V -> Evans I-II | 10 |
| Garden III-IV -> Garden I-II | 6 |
| Garden III-IV -> Evans I-II | 6 |
| Garden I-II -> Evans I-II | 5 |
| Evans III-V -> Garden III-IV | 5 |
| Garden I-II -> Garden III-IV | 3 |
| Garden III-IV -> no fracture | 3 |
| subtrochanteric -> Evans III-V | 3 |
| Evans I-II -> no fracture | 2 |
| no fracture -> Garden III-IV | 2 |
| Garden I-II -> no fracture | 2 |
| subtrochanteric -> Evans I-II | 1 |
| subtrochanteric -> no fracture | 1 |
| Evans III-V -> Garden I-II | 1 |
