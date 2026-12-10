# Run notes: A3_geometry_1152

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Push round (Analysis/26 section 9): MaskGeo-Net at the larger input size 768x1152 (seed 2026), oracle test; judged by the stage-1 pass rule (Analysis/26 section 9.4)

**2. What changed compared with the previous run** (config, code commit, data, folds): MaskGeo-Net (variant `A3`) with a 768 × 1152 input instead of 512 × 768; everything else identical to seed 2026 (commit 7cc3cec); oracle test; 337 min (2.4 times MaskGeo-Net).

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .817 (.781–.848), accuracy 87.9%, Dice .767, Garden I-II recall .579; against the backbone −.009 (p = .53), against MaskGeo-Net seed 2026 −.021 (p = .12, Holm .24) (`results/analysis/P_push_round_vs_backbone/`). Oracle: .819 (+.002). Test ensemble .809 (not used to judge).

**4. What we learnt** (did the hypothesis hold? anything surprising?): confirms the fold-0 screen: a larger input does not help classification here, and Dice did not improve either; 512 × 768 stays.

**5. Decision / next step:** fails stage 1 of the pass rule; supplement, extension examined, and the measured answer to the image-size question (`Analysis/27`).
