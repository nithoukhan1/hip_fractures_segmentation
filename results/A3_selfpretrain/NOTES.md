# Run notes: A3_selfpretrain

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Last round (Analysis/30 section 5): MaskGeo-Net with self-supervised masked-image pre-training of its U-Net on each fold's training x-rays (50 epochs), seed 2026; judged by Analysis/30 section 7

**2. What changed compared with the previous run** (config, code commit, data, folds): option `--selfpretrain-epochs 50`: before the normal training, each fold's U-Net learns without labels to redraw hidden patches (60% of 32 x 32 squares) of that fold's training x-rays; otherwise identical to MaskGeo-Net seed 2026 (code commit 7a114de); oracle and deletion tests; 277 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .808, accuracy 86.7%, Dice .767, Garden I-II recall .561; against the backbone −.018 (p = .28); against the backbone with the same pre-training −.019; against MaskGeo-Net seed 2026 −.030 (p = .052) (`results/analysis/P_last_round_vs_backbone/`). Redrawing loss fell from about .88 to .39 in every fold. Test ensemble .785.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the pre-training worked as a task (the network learned to redraw hip x-rays) but did not help grading: training cross-entropy still fell below .006 by epoch 40, the 62 systematic errors stayed (61 still wrong), and model-specific errors doubled (41 against 19). The supervised stage also started further from a solution (training cross-entropy at epoch 10 .196 against .140 without pre-training).

**5. Decision / next step:** fails stage 1 (Analysis/30 section 7) on all four criteria. Supplement, extension examined (`Analysis/32`). Hard stop: MaskGeo-Net is final.
