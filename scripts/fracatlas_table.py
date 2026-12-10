#!/usr/bin/env python3
"""FracAtlas table of the paper (Analysis/22 section 3.5), from the per-hip files of the filed FracAtlas tests.

For each run: fracture AUC; accuracy, sensitivity and specificity at the run's own HUSJA-UA threshold (as filed);
Dice on the fractured hips (missed = 0, as filed); and, added by the rule, the sensitivity at a fixed specificity of
0.90: the threshold is the lowest score that still calls at most 10% of the 125 healthy hips fractured (at least 113
of 125 healthy hips below it), so it compares how well each model ranks the hips without its HUSJA-UA threshold.
Nothing is fitted on FracAtlas for the paper's main numbers; the 0.90 operating point is a threshold-free summary.
Reading aids (Step 54): rows ranked by AUC (threshold-free), ties by the sensitivity at specificity 0.90; the best
value of each column (rounded as printed) is in bold.

    python scripts/fracatlas_table.py --name P_fracatlas_table
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
# (name in the table, per_hip.csv, metrics.json holding "runs"/<run>)
SOURCES = [
    ("MaskGeo-Net (proposed), seed 2026", "N_fracatlas_geometry", "A3_geometry"),
    ("MaskGeo-Net (proposed), seed 3026", "A3_geometry_s3026/fracatlas", "A3_geometry_s3026"),
    ("MaskGeo-Net (proposed), seed 4026", "A3_geometry_s4026/fracatlas", "A3_geometry_s4026"),
    ("Ablation: geometry without region pooling", "A3G_geometry_no_region/fracatlas", "A3G_geometry_no_region"),
    ("SegFormer-B2, seed 2026", "N_fracatlas_zero_shot", "S09_segformer_b2"),
    ("SegFormer-B2, seed 3026", "S09_segformer_b2_s3026/fracatlas", "S09_segformer_b2_s3026"),
    ("SegFormer-B2, seed 4026", "S09_segformer_b2_s4026/fracatlas", "S09_segformer_b2_s4026"),
    ("ConvNeXt U-Net (the backbone), seed 2026", "N_fracatlas_zero_shot", "S10_m0_convnext_unet"),
    ("ConvNeXt U-Net (the backbone), seed 3026", "S10_m0_convnext_unet_s3026/fracatlas", "S10_m0_convnext_unet_s3026"),
    ("ConvNeXt U-Net (the backbone), seed 4026", "S10_m0_convnext_unet_s4026/fracatlas", "S10_m0_convnext_unet_s4026"),
    ("ResNet-34 U-Net", "N_fracatlas_zero_shot", "S07_unet_r34"),
    ("ResNet-34 DeepLabV3+", "N_fracatlas_zero_shot", "S08_deeplabv3p_r34"),
    ("YOLOv8s-seg 1024 (the article's method)", "N_fracatlas_zero_shot", "S01_yolov8s_seg_1024"),
    ("YOLO11s-seg 1024", "N_fracatlas_zero_shot", "S03_yolo11s_seg_1024"),
    ("DenseNet-121 classifier", "N_fracatlas_zero_shot", "S04_densenet121"),
    ("EfficientNet-B4 classifier", "N_fracatlas_zero_shot", "S05_efficientnet_b4"),
    ("ConvNeXt-Tiny classifier", "N_fracatlas_zero_shot", "S06_convnext_tiny"),
    ("Full first design (hierarchy, shared trunk, logit adjustment)", "N_fracatlas_zero_shot", "A6_slgnet"),
]
SPEC = 0.90


def sens_at_spec(y: np.ndarray, s: np.ndarray, spec: float = SPEC) -> tuple[float, float]:
    """Sensitivity and the threshold at the lowest cut that keeps specificity >= spec (ties count as fractured)."""
    neg = np.sort(s[y == 0])
    k = int(np.ceil(spec * len(neg)))          # at least k healthy hips must lie strictly below the cut
    cut = np.nextafter(neg[k - 1], np.inf) if k > 0 else -np.inf
    while (neg < cut).mean() < spec:
        cut = np.nextafter(cut, np.inf)
    return float((s[y == 1] >= cut).mean()), float(cut)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args(argv)
    res = Path(a.results)
    rows = []
    for name, folder, run in SOURCES:
        per = res / folder / run / "per_hip.csv"
        met = json.loads((res / folder / "metrics.json").read_text())["runs"][run]
        with open(per, newline="") as f:
            hips = list(csv.DictReader(f))
        y = np.array([int(h["y"]) for h in hips])
        s = np.array([float(h["score"]) for h in hips])
        se90, cut = sens_at_spec(y, s)
        rows.append({"model": name, "run": run, "n": len(y), "n_fractured": int(y.sum()),
                     "accuracy": met["accuracy"], "sensitivity": met["sensitivity"],
                     "specificity": met["specificity"], "auc": met["auc"]["auc"], "auc_lo": met["auc"]["lo"],
                     "auc_hi": met["auc"]["hi"], "dice": (met.get("dice") or {}).get("estimate"),
                     "sensitivity_at_specificity_090": se90, "cut_at_specificity_090": cut})
    out = res / "analysis" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "fracatlas_table.json").write_text(json.dumps(rows, indent=2))
    f3 = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["# FracAtlas zero-shot table (Analysis/22 section 3.5)", "",
             "148 hips of another hospital (23 fractured, 125 healthy). Each model as trained on HUSJA-UA (5 fold "
             "models averaged). Accuracy, sensitivity and specificity at its own HUSJA-UA threshold; sensitivity at "
             "specificity 0.90 = threshold-free summary (the cut that calls at most 10% of the healthy hips fractured)."
             " Dice: fractured hips, missed = 0. Ranked by AUC (ties: sensitivity at specificity 0.90); bold = best "
             "value of each column.", "",
             "| Rank | Model | Accuracy | Sensitivity | Specificity | AUC (95% CI) | Sensitivity at specificity 0.90 | Dice |",
             "|---|---|---|---|---|---|---|---|"]
    order = sorted(rows, key=lambda r: (-round(r["auc"], 3), -r["sensitivity_at_specificity_090"]))
    keys = ["accuracy", "sensitivity", "specificity", "auc", "sensitivity_at_specificity_090", "dice"]
    best = {k: max(round(r[k], 3) for r in rows if r[k] is not None) for k in keys}
    b = lambda r, k, txt: f"**{txt}**" if r[k] is not None and round(r[k], 3) == best[k] else txt  # noqa: E731
    for i, r in enumerate(order):
        lines.append(f"| {i + 1} | {r['model']} | {b(r, 'accuracy', f3(r['accuracy']))} | "
                     f"{b(r, 'sensitivity', f3(r['sensitivity']))} | {b(r, 'specificity', f3(r['specificity']))} | "
                     f"{b(r, 'auc', f3(r['auc']))} ({f3(r['auc_lo'])}–{f3(min(r['auc_hi'], 1.0))}) | "
                     + b(r, 'sensitivity_at_specificity_090', f"{f3(r['sensitivity_at_specificity_090'])} "
                         f"({round(r['sensitivity_at_specificity_090'] * 23)} of 23)") + " | "
                     f"{b(r, 'dice', f3(r['dice']))} |")
    (out / "fracatlas_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
