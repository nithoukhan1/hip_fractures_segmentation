# Run notes: A3S_shape_encoder

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Push round (Analysis/26 section 9): MaskGeo-Net with an outline-shape encoder added (seed 2026), oracle test; judged by the stage-1 pass rule (Analysis/26 section 9.4)

**2. What changed compared with the previous run** (config, code commit, data, folds): variant `A3S`: MaskGeo-Net plus a small network that reads the predicted outline itself at 1/4 size with position channels and adds 64 learned shape numbers (about 70,000 extra weights); otherwise identical to MaskGeo-Net seed 2026 (commit 7cc3cec); oracle test; 150 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .820 (.785–.850), accuracy 88.4%, Dice .770, Garden I-II recall .544; against the backbone −.006 (p = .66), against MaskGeo-Net seed 2026 −.018 (p = .15, Holm .24) (`results/analysis/P_push_round_vs_backbone/`). Oracle: .849 with the true outline (+.029, the highest oracle value of any model). Test ensemble .758 (not used to judge).

**4. What we learnt** (did the hypothesis hold? anything surprising?): shape carries grade information only when the outline is accurate; with the predicted outline (Dice about .77) the gain is lost. Points to outline quality as the limit of mask-guided classification on this dataset.

**5. Decision / next step:** fails stage 1 of the pass rule; supplement, extension examined (`Analysis/27`).
