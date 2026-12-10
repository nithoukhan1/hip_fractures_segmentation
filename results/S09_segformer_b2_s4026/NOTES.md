# Run notes: S09_segformer_b2_s4026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Final round (Analysis/28 section 5): SegFormer-B2, seed 4026, then FracAtlas; three-seed comparison

**2. What changed compared with the previous run** (config, code commit, data, folds): SegFormer-B2 as `S09_segformer_b2`, seed 4026, then FracAtlas (commit 77d6bbf); 172 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .816, accuracy 87.7%, Dice .769, Garden I-II recall .614; FracAtlas specificity .944, AUC .970. MaskGeo-Net seed 4026 minus this run: macro-F1 +.011 (Holm p .85) (`results/analysis/P_three_seed_s4026_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): SegFormer-B2 over three seeds: .817, .802, .816 (mean .812); best FracAtlas specificity of all models.

**5. Decision / next step:** three-seed comparison of the paper (`Analysis/29`).
