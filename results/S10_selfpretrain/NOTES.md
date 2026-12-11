# Run notes: S10_selfpretrain

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Last round (Analysis/30 section 5): backbone ConvNeXt U-Net with the same self-supervised pre-training, seed 2026; recipe-matched comparator

**2. What changed compared with the previous run** (config, code commit, data, folds): option `--selfpretrain-epochs 50` on the backbone ConvNeXt U-Net, seed 2026 (code commit 7a114de); deletion test; 262 min. Recipe-matched comparator for `A3_selfpretrain`.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .827, accuracy 88.1%, Dice .779; against the backbone without pre-training +.001 (p = .94) (`results/analysis/P_last_round_vs_backbone/`). Test ensemble .762.

**4. What we learnt** (did the hypothesis hold? anything surprising?): self-supervised pre-training on the training x-rays leaves the backbone unchanged; the redrawing loss fell as in MaskGeo-Net.

**5. Decision / next step:** comparator only; recorded in `Analysis/32`.
