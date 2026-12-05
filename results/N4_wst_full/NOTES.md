# Run notes: N4_wst_full

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Weak-Spot-Targeted Fracture Network (Analysis/16 section 9) on 5 folds and the test set; judged by Rule A (Analysis/16 section 9.1) (Step 40)

**2. What changed compared with the previous run** (config, code commit, data, folds): new network (code bc3b8c6): the ConvNeXt U-Net plus mask geometry, a zoom member with its own encoder, grade smoothing 0.1 within the location, fixed 0.5/0.5 averaging and the evidence-gated score, with intensity augmentation; settings fixed in `Analysis/16` section 9.3; 5 folds and the test set, 226 min on T4 x2.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .817, accuracy 87.8%, Dice (missed = 0) .761, AUC .984; test ensemble accuracy 85.2%, macro-F1 .776, Dice .718 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.009 (p = .49), Dice −.015 (p < .0001, lower); test ensemble level (`results/analysis/N4_wst_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed. Grade and location errors did not change (64 and 34 against 65 and 34 for the ConvNeXt U-Net). The evidence gate lowered AUC from .994 (without the gate) to .984 and raised missed fractures from 19 to 26 (21 of the 26 have an empty mask). Members alone: whole-femur .819, zoom .788; without the gate .812. The zoom crop finds the fracture (pointing game .993).

**5. Decision / next step:** fails Rule A (`Analysis/16` section 9.1, parts 1 and 2); see section 10. Stop and decide together with the person.
