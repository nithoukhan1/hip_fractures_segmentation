# Run notes: N6_sdo_sd

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Ablation of the Self-Distilled, Outline-Debiased ConvNeXt U-Net: self-distillation only (Analysis/18 section 7.2); secondary (Step 45)

**2. What changed compared with the previous run** (config, code commit, data, folds): the decision run without the outline weights (self-distillation only); code b6b690f; 138 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .819, accuracy 87.9%, Dice .776; test ensemble 85.2%, .767 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.007 (p = .61) (`results/analysis/N6_sdo_sd_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): self-distillation alone does not stop memorisation (class loss .0024 at epoch 60): the network's own past predictions become one-hot too. It fixed 2 of the 79 systematic errors.

**5. Decision / next step:** secondary (ablation); reported in `Analysis/18` section 9.
