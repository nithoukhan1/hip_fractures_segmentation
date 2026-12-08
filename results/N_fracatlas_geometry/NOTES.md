# Run notes: N_fracatlas_geometry

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Paper run (Analysis/22): FracAtlas zero-shot test of the filed proposed model SLG-Net with region geometry (A3_geometry, seed 2026)

**2. What changed compared with the previous run** (config, code commit, data, folds): no training: the filed A3_geometry fold models (seed 2026) on the 148 FracAtlas hips with their HUSJA-UA threshold, the job of N_fracatlas_zero_shot; 1.1 min.

**3. Result** (key numbers, and the file they come from): AUC .974, sensitivity 1.000, specificity .760, accuracy .797, Dice .510 (`metrics.json`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the proposed model's threshold transfers much better than the ConvNeXt U-Net's (specificity .568) and the full SLG-Net's (.296).

**5. Decision / next step:** FracAtlas row of the paper (`Analysis/23`).
