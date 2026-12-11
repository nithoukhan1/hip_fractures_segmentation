# Run notes: S10_elr

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Last round (Analysis/30 section 5): backbone ConvNeXt U-Net with the same early-learning regularisation, seed 2026; recipe-matched comparator

**2. What changed compared with the previous run** (config, code commit, data, folds): option `--elr` on the backbone ConvNeXt U-Net, seed 2026 (code commit 7a114de); deletion test; 135 min. Recipe-matched comparator for `A3_elr`.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .814, accuracy 87.3%, Dice .775; against the backbone without it −.011 (p = .40) (`results/analysis/P_last_round_vs_backbone/`). Test ensemble .797. Its out-of-fold Youden fracture threshold is unusually low (0.00005), because the regularisation compresses the class probabilities.

**4. What we learnt** (did the hypothesis hold? anything surprising?): early-learning regularisation does not help the backbone either.

**5. Decision / next step:** comparator only; recorded in `Analysis/32`.
