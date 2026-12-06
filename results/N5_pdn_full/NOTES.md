# Run notes: N5_pdn_full

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Peer-Distilled Fracture Network (Analysis/17 sections 5 and 9) on 5 folds and the test set; judged by Rule A for three models (Analysis/17 section 9.1) (Step 43)

**2. What changed compared with the previous run** (config, code commit, data, folds): new network (`pdn:convnext_tiny.dinov3_lvd1689m:mit_b2`, src/femurseg/pdnet.py): the DINOv3 ConvNeXt U-Net trained with a SegFormer peer by two-way distillation (temperature 2, weight 1, 10-epoch ramp); the main network decides; code e6b29b9; 321 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .755, accuracy 84.6%, Dice .761, AUC .984; test ensemble 86.7%, .802, Dice .712 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.070 (p = .0006, lower). Secondary: peer alone .794 (test .820), pair .788 (`results/analysis/N5_pdn_full_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed: the main network inherited the slow fitting of the DINOv3 weights, and distillation pulled the peer down too (.794 against .817 for the SegFormer trained alone).

**5. Decision / next step:** fails Rule A for three models (`Analysis/17` section 9.1); see section 10. Stop and decide together with the person.
