# Run notes: S10_m0_convnext_unet_s3026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Final round (Analysis/28 section 5): backbone ConvNeXt U-Net, seed 3026, with the region-deletion test, then FracAtlas; three-seed comparison

**2. What changed compared with the previous run** (config, code commit, data, folds): the backbone (ConvNeXt U-Net) as `S10_m0_convnext_unet`, seed 3026, with the region-deletion test, then FracAtlas (commit 77d6bbf); 152 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .822, accuracy 88.0%, Dice .777, Garden I-II recall .596; FracAtlas specificity .760, AUC .964. MaskGeo-Net seed 3026 minus this run: macro-F1 −.001 (Holm p .96); deletion +15.3 points more decisions lost for MaskGeo-Net (p < .001) (`results/analysis/P_three_seed_s3026_vs_baselines/`, `P_interp_three_seed_s3026/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the backbone is very stable across seeds (.825, .822, .820).

**5. Decision / next step:** three-seed comparison of the paper (`Analysis/29`).
