# Run notes: A3G_geometry_no_region

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Paper run (Analysis/22): ablation, SLG-Net with region geometry without region pooling (seed 2026), oracle test, then FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): the proposed model without region pooling (variant A3G: the head reads the global context and the eight outline measurements only), seed 2026, oracle test, then FracAtlas; 146 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .811, accuracy 87.4%, Dice .779; against the proposed model (seed 2026) −.027 (p = .071), against the ConvNeXt U-Net −.015 (p = .29) (`results/analysis/P_segformer_seed2_ablation_backbone/`). Oracle: no decision changes; the true outline moves its probabilities by .0004 on average (`results/analysis/P_interp_oracle_risk/`). FracAtlas specificity .456.

**4. What we learnt** (did the hypothesis hold? anything surprising?): without pooling inside the outline, the head ignores the outline measurements; the geometry is only used together with region pooling.

**5. Decision / next step:** ablation row of the paper (`Analysis/23`).
