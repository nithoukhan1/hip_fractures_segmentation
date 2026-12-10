# Run notes: S10_m0_convnext_unet_s4026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Final round (Analysis/28 section 5): backbone ConvNeXt U-Net, seed 4026, with the region-deletion test, then FracAtlas; three-seed comparison

**2. What changed compared with the previous run** (config, code commit, data, folds): the backbone, seed 4026, with the region-deletion test, then FracAtlas (commit 77d6bbf); 146 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .820, accuracy 88.1%, Dice .780, Garden I-II recall .614; FracAtlas specificity .680, AUC .963. MaskGeo-Net seed 4026 minus this run: macro-F1 +.007 (Holm p .85); deletion +19.0 points (p < .001) (`results/analysis/P_three_seed_s4026_vs_baselines/`, `P_interp_three_seed_s4026/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): same as seed 3026: the backbone's seed spread is small (SD .003).

**5. Decision / next step:** three-seed comparison of the paper (`Analysis/29`).
