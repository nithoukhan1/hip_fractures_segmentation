# Run notes: A3A_attention_pool

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Push round (Analysis/26 section 9): MaskGeo-Net with mask-guided attention pooling added (seed 2026), oracle test; judged by the stage-1 pass rule (Analysis/26 section 9.4)

**2. What changed compared with the previous run** (config, code commit, data, folds): variant `A3A`: MaskGeo-Net plus four learned queries that attend inside the predicted outline (mask-guided attention pooling, about 0.2 million extra weights); otherwise identical to MaskGeo-Net seed 2026 (same folds, 60 epochs, 512 × 768, commit 7cc3cec); oracle test; 151 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .811 (95% interval .777–.841), accuracy 87.8%, Dice (all fractures) .770, Garden I-II recall .561; against the backbone −.014 (p = .26), against MaskGeo-Net seed 2026 −.026 (p = .047, Holm across the three candidates .142) (`results/analysis/P_push_round_vs_backbone/`). Oracle: .835 with the true outline (+.023). Test ensemble .810 (not used to judge).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the extra region summaries did not help; fold-to-fold spread widened (.771–.846) and the true-outline gain tripled, so the queries lean more on an exact outline than the plain region average does.

**5. Decision / next step:** fails stage 1 of the pass rule (Analysis/26 section 9.4); reported in the supplement as an extension examined (`Analysis/27`).
