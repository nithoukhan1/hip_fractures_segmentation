# Run notes: N5_dinov3_unet

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the DINOv3 ConvNeXt U-Net (Analysis/17 section 9) on 5 folds and the test set; judged by Rule A for three models (Analysis/17 section 9.1) (Step 43)

**2. What changed compared with the previous run** (config, code commit, data, folds): the ConvNeXt U-Net unchanged except the encoder weights: DINOv3 self-supervised (`convnext_tiny.dinov3_lvd1689m`) instead of ImageNet-22k; code e6b29b9; 143 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .760, accuracy 84.1%, Dice .751, AUC .980; test ensemble 85.2%, .762, Dice .700 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.066 (p = .0004, lower), Dice −.026 (lower) (`results/analysis/N5_dinov3_unet_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed: DINOv3 weights fitted much more slowly under the fixed recipe (fold 0 training class loss .39 at epoch 31 against .006 for ImageNet weights) and the network was worse on every error kind (36 missed against 19).

**5. Decision / next step:** fails Rule A for three models (`Analysis/17` section 9.1); see section 10. Stop and decide together with the person.
