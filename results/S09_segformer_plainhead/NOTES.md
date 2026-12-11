# Run notes: S09_segformer_plainhead

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** SegFormer-B2 trunk with a plain class head, the fair backbone of A3_segformer (Analysis/33): seed 2026, deletion test, FracAtlas

**2. What changed compared with the previous run** (config, code commit, data, folds): trunk `--net slg:mit_b2:A1`: the same SegFormer-B2 trunk and binary mask with a plain 6-class head on the global context only; seed 2026 (code commit d9893a4); deletion test, FracAtlas; 166 min.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .805, accuracy 86.8%, Dice .764, Garden I-II recall .579; against the original SegFormer-B2 seed 2026 −.013 (p = .37) (`results/analysis/P_segformer_trunk_stage1/`). Test ensemble .790. FracAtlas: accuracy .723, specificity .680, sensitivity .957, AUC .968.

**4. What we learnt** (did the hypothesis hold? anything surprising?): a class head on SegFormer is not better than reading the class off the 6-colour mask (original SegFormer-B2 .817). On FracAtlas its 40 false alarms are mostly hips where its own mask is empty (22 of 40).

**5. Decision / next step:** fair backbone of `A3_segformer` for the stage-1 rule of Analysis/33; filed in Analysis/34.
