# Run notes: N3_fracyolo_predict

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Predictions of the Fracture-Aware Multi-Task YOLO from the 5 fold weights trained by N3_fracyolo (no retraining); the decision run judged by the pass rule of Analysis/15 section 9.3

**2. What changed compared with the previous run** (config, code commit, data, folds): no training. The 5 final weight files of `N3_fracyolo` (100 epochs each; md5 in `folds/fold*/fold_meta.json`), predicted with the half-precision fix of Step 36 (code 79fdde4); settings, decision rule and threshold rule unchanged.

**3. Result** (key numbers, and the file they come from): out of fold macro-F1 .724, accuracy 84.2%, Dice (missed = 0) .765, AUC .993; test ensemble accuracy 87.1%, macro-F1 .792, Dice .727 (`summary.md`). Against the ConvNeXt U-Net out of fold: macro-F1 −.101 (p = .0002); test ensemble level (`results/analysis/N3_fracyolo_vs_baselines/`).

**4. What we learnt** (did the hypothesis hold? anything surprising?): the hypothesis failed. Missed fractures fell from 51 (YOLOv8s-seg) to 24, but the head graded most neck Garden I-II fractures as Garden III-IV (5 of 57 right), so class errors rose from 113 to 133. "YOLO only" on this network: macro-F1 .765; "head only": .679.

**5. Decision / next step:** fails the pass rule of `Analysis/15` section 9.3 (parts 1 and 2); see section 9.6. Stop and decide together with the person.
