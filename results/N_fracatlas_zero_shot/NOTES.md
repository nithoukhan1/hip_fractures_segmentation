# Run notes: N_fracatlas_zero_shot

*Filled in after each run. Keep it short: 5–10 lines are enough. Numbers come from this folder's files.*

**1. Why (purpose and hypothesis):** the FracAtlas external test, zero-shot (`Analysis/11` section 8): do the models trained on HUSJA-UA find fractures on another hospital's x-rays without retraining?

**2. What changed compared with the previous run** (config, code commit, data, folds): no training. `scripts/eval_fracatlas.py` on the 148 FracAtlas hips (23 fractured) with the 5 fold models of 10 runs (the baselines and SLG-Net) and each run's own HUSJA-UA threshold. Code `2fda233`, one T4, 5 min.

**3. Result** (`summary.md`, `metrics.json`, `<run>/per_hip.csv`):
- Fracture AUC .89–.97 for every model: ConvNeXt U-Net .972 (highest), SegFormer-B2 .967, SLG-Net .967, YOLOv8s-seg .922, YOLO11s-seg .886.
- At the HUSJA-UA threshold, specificity is .30–.74 for the models with a low threshold (ConvNeXt U-Net .568, SLG-Net .296, YOLOv8s-seg .520) and .90–.96 for the three pixel segmenters (ResNet-34 U-Net, ResNet-34 DeepLabV3+, SegFormer-B2).
- Dice against the FracAtlas outlines .44–.52; pointing game 13–19 of 23.

**4. What we learnt:** every model ranks FracAtlas fractures well, but most HUSJA-UA thresholds do not transfer: the score distribution shifts on the new hospital's images. Only 23 fractured hips (about 10 patients), so the intervals are wide.

**5. Decision / next step:** add the segment-and-zoom network (`N_fracatlas_segzoom`, needs its weights); see `Analysis/11` section 8.5.
