# Run notes: A3_lossmc

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Loss run (Analysis/38 section 5, Analysis/39): MaskGeo-Net seed 2026 trained with the mask-consistent margin loss (LDAM-DRW + mask-class consistency 0.1); oracle and deletion tests

**2. What changed compared with the previous run** (config, code commit, data, folds): as `A3_geometry` (seed 2026, same folds and schedule) with `--lossmc`: the class cross-entropy replaced by label-distribution-aware margins (largest 0.5, subtrochanteric) with class-balanced weights (beta .999) from epoch 46 of 60, plus mask-class consistency (weight 0.1). Code commit 141820b; 148 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .836, accuracy 88.7%, balanced accuracy .816, Dice .770, Garden I-II recall .614; against MaskGeo-Net as filed −.002 (p = .85); against the backbone +.010 (p = .40); against the backbone with the same loss +.010 (p = .39) (`results/analysis/P_loss_run/`). False alarms 10 → 2, missed fractures 13 → 24, grade errors 60 → 60 (`anatomy.md`). Test ensemble .788.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the consistency term worked mechanically (fewer false alarms) but the margins and weights did not reach the grade decision: the class loss was already about .0003 by epoch 45 (memorised), as report 38 predicted.

**5. Decision / next step:** fails the pass rule of Analysis/38 section 5 (criteria 1-3 fail; 4 and 5 met). MaskGeo-Net stays as filed (Analysis/40).
