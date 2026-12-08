# Run notes: A3_geometry_s3026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Paper run (Analysis/22): the proposed model SLG-Net with region geometry, second seed (3026), oracle and deletion tests, then FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): the filed proposed model (A3_geometry) unchanged, seed 3026 instead of 2026; deletion test added (the filed run had the oracle test only); then FracAtlas zero-shot inside the run; code 79a9797 (checked byte-identical to A-v1-frozen for this model); 150 min on T4 x2 (a second launch on 2026-12-08).

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .821, accuracy 87.7%, Dice .774, AUC .996; test one model 86.5%, ensemble 84.8% (`summary.md`). Deletion: 70.9% of correct fractured decisions lost, control 0.9%; against the ConvNeXt U-Net +21.5 points (p < .001; `results/analysis/P_interp_s3026/`). Oracle 915 → 933 (p < .001). FracAtlas: AUC .976, specificity .808, sensitivity 1.000 (`fracatlas/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): seed noise is larger than the fold-0 check suggested: .821 against .838 for seed 2026, so the filed .838 was a lucky seed.

**5. Decision / next step:** one of the three seeds of `Analysis/22`; verdict in `Analysis/23`.
