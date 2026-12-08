# Run notes: A3_geometry_s4026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Paper run (Analysis/22): the proposed model SLG-Net with region geometry, third seed (4026), oracle and deletion tests, then FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): as A3_geometry_s3026, seed 4026; 143 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .827, accuracy 88.5%, Dice .768 (significantly below the ConvNeXt U-Net, −.009), AUC .996; test one model 87.0%, ensemble 87.1% (`summary.md`). Deletion 76.2% lost, control 1.1%; against the ConvNeXt U-Net +27.0 points (p < .001; `results/analysis/P_interp_s4026/`). FracAtlas: AUC .967, specificity .904, sensitivity .957.

**4. What we learnt** (did the hypothesis hold? anything surprising?): close to the mean of the three seeds; the deletion result repeats in this seed.

**5. Decision / next step:** one of the three seeds of `Analysis/22`; verdict in `Analysis/23`.
