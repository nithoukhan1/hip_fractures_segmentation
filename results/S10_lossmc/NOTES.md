# Run notes: S10_lossmc

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Loss run, fairness control (Analysis/38 section 5, Analysis/39): backbone ConvNeXt U-Net seed 2026 with the same mask-consistent margin loss; deletion test

**2. What changed compared with the previous run** (config, code commit, data, folds): as `S10_m0_convnext_unet` (seed 2026) with `--lossmc` (same loss as `A3_lossmc`); the fairness control. Code commit 141820b; 147 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .825 (backbone .825, p = 1.0), accuracy 88.0%, Dice .784 (highest of 58 five-fold runs; against .777 p = .40), Garden I-II recall .684 (.544 before); grade errors 65 → 71 (`results/analysis/P_loss_run/`). Test ensemble .785.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the loss does not help the backbone's classification either; it trades Garden I-II recall for other grade errors.

**5. Decision / next step:** control for Analysis/38 section 5 criterion 4; reported in Analysis/40.
