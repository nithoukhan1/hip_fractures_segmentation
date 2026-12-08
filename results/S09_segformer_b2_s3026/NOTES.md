# Run notes: S09_segformer_b2_s3026

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Paper run (Analysis/22): SegFormer-B2 second seed (3026), then FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): SegFormer-B2 (S09_segformer_b2) unchanged, seed 3026; then FracAtlas; 168 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .802 (first seed .817), accuracy 86.8%, Dice .766; test ensemble 87.1%. FracAtlas AUC .981, specificity .952, sensitivity .870.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the strongest outside baseline also varies by .015 between seeds.

**5. Decision / next step:** second seed of the strongest outside baseline for `Analysis/22`; used in `Analysis/23`.
