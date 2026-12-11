# Run notes: A3_elr

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Last round (Analysis/30 section 5): MaskGeo-Net with early-learning regularisation (beta 0.7, lambda 3), seed 2026; judged by Analysis/30 section 7

**2. What changed compared with the previous run** (config, code commit, data, folds): option `--elr`: early-learning regularisation of the class output (Liu et al., NeurIPS 2020; beta 0.7, lambda 3); otherwise identical to MaskGeo-Net seed 2026 (code commit 7a114de); oracle and deletion tests; 140 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .792, accuracy 86.8%, Dice .764, Garden I-II recall .491; against the backbone −.033 (p = .016); against the backbone with the same regularisation −.022; against MaskGeo-Net seed 2026 −.045 (p = .002) (`results/analysis/P_last_round_vs_backbone/`). Test ensemble .766.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the regularisation did not stop memorisation: its term reached about −7.2 (agreement of prediction and running target about .999), because the running target follows the prediction once it is memorised; training cross-entropy was still .006 at epoch 40. It made MaskGeo-Net significantly worse.

**5. Decision / next step:** fails stage 1 (Analysis/30 section 7) on all four criteria. Supplement, extension examined (`Analysis/32`). Hard stop: MaskGeo-Net is final.
