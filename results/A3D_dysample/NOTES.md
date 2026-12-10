# Run notes: A3D_dysample

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Final round (Analysis/28 section 6): MaskGeo-Net with DySample upsampling in the decoder (seed 2026), oracle test; judged by the pass rule of Analysis/28 section 7

**2. What changed compared with the previous run** (config, code commit, data, folds): variant `A3D`: MaskGeo-Net with DySample (learned point-sampling upsampler, Liu et al. ICCV 2023) in each 2x upsampling step of the decoder, 40,096 extra weights; otherwise identical to MaskGeo-Net seed 2026 (commit 77d6bbf); oracle test; 174 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .834 (.798–.863), accuracy 89.1%, Dice .771, Garden I-II recall .667; against the backbone +.008 (p = .54), against MaskGeo-Net seed 2026 −.004 (p = .71) (`results/analysis/P_final_round_vs_backbone/`). Oracle .822 (−.012). Test ensemble .791.

**4. What we learnt** (did the hypothesis hold? anything surprising?): the learned upsampler neither sharpened the outlines (Dice .771 against .777) nor moved the grades; the result sits inside MaskGeo-Net's own seed range (.821–.838).

**5. Decision / next step:** fails stage 1 of the pass rule (Analysis/28 section 7); below .840, so no stage 2. Supplement, extension examined (`Analysis/29`).
