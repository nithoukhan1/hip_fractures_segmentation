# Run notes: N3_fracyolo

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** Decision run of the Fracture-Aware Multi-Task YOLO (Analysis/15 section 9); trained all 5 folds, then every fold stopped in the final half-precision validation before predicting (Analysis/15 section 9.5); predictions come from N3_fracyolo_predict

**2. What changed compared with the previous run** (config, code commit, data, folds): first run of the new method (code at b9749a9). Same folds, test set and protocol as the YOLOv8s-seg baseline (`S01_yolov8s_seg_1024`): COCO weights, 1024 px, 100 epochs, batch 8, final weights, no validation-based choice; plus the five modules and outlines at 1/2 resolution (`config.json`).

**3. Result** (key numbers, and the file they come from): no predictions. Every fold trained the full 100 epochs (about 176 min each; 529 min in all, `run_meta.json`), then stopped in Ultralytics' final half-precision validation with `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half` in the new head (`folds/fold*/log_tail.txt`); `metrics.json` lists folds 0-4 as failed.

**4. What we learnt** (did the hypothesis hold? anything surprising?): nothing about the method yet. The bug sat in the head's pooling (float32 vector into half-precision weights); training under mixed precision hid it, and the CPU tests never use half precision. A fold takes about 176 min on one T4, not the 130 min estimated.

**5. Decision / next step:** fixed and tested in Step 36 (`Analysis/15` section 9.5). The saved final weights of the 5 folds (`work/N3_fracyolo/train/fold*/weights/last.pt` in this Kaggle version's output) are scored without retraining by `N3_fracyolo_predict`, and the pass rule applies to those predictions.
