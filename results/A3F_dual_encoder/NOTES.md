# Run notes: A3F_dual_encoder

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Final round (Analysis/28 section 6): MaskGeo-Net with the SegFormer MiT-B2 encoder fused with ConvNeXt-Tiny (seed 2026), oracle test; judged by the pass rule of Analysis/28 section 7

**2. What changed compared with the previous run** (config, code commit, data, folds): variant `A3F`: MaskGeo-Net with the SegFormer MiT-B2 encoder (ImageNet) added to the ConvNeXt-Tiny features at 1/4 to 1/32 by zero-initialised 1x1 convolutions (24.7 million extra weights); otherwise identical to MaskGeo-Net seed 2026 (commit 77d6bbf); oracle test; 309 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .793 (.757–.828), accuracy 87.2%, Dice .767, Garden I-II recall .474; against the backbone −.032 (p = .036), against MaskGeo-Net seed 2026 −.044 (p = .002, Holm across the two candidates .004). Oracle .817 (+.024). Test ensemble .818 (not used to judge).

**4. What we learnt** (did the hypothesis hold? anything surprising?): fusing the two encoders in one network did not capture the gain of averaging two separate networks (.840); with twice the encoder capacity the model fits the training grades even more and generalises worse.

**5. Decision / next step:** fails stage 1 (significantly lower); supplement, extension examined (`Analysis/29`).
