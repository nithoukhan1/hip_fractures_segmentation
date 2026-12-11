# Run notes: A3_medsam

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** SAM run (Analysis/35 section 4, Analysis/36): filed MaskGeo-Net seed 2026 with self-prompted MedSAM refinement; oracle, deletion and unrefined tests

**2. What changed compared with the previous run** (config, code commit, data, folds): no training: the filed `A3_geometry` fold weights (seed 2026) loaded unchanged (reproduced: same top class for all 1,043 femurs, largest score difference .0009); a box around MaskGeo-Net's predicted region (probability at least .5, +10%) prompts MedSAM (`wanglab/medsam-vit-base`), whose mask decoder was fine-tuned on each fold's 543-545 training femurs with a mask (20 epochs, loss .27 to .12); the heads read the refined outline. Code commit 35cf8d1; 29 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .837, accuracy 88.7%, Dice .766 (detected fractures .798), Garden I-II recall .632; against MaskGeo-Net seed 2026 −.001 (p = .88); against the backbone seed 2026 +.011 (p = .35); Dice lower than both (p < .05) because 27 fractured femurs fall below the new threshold (13 for MaskGeo-Net) (`results/analysis/P_medsam_run/`). Refinement changed the top class of 15 of 1,043 femurs. Test ensemble .773.

**4. What we learnt** (did the hypothesis hold? anything surprising?): as report 35 predicted from the perfect-outline test: a better outline cannot move the decision much. MedSAM's outlines were slightly better on detected fractures (Dice .798 against .792) but the decisions did not improve.

**5. Decision / next step:** fails the pass rule of Analysis/35 section 4 on three of four criteria (only accuracy is met). MaskGeo-Net stays as filed (Analysis/37).
