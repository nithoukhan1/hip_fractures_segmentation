#!/usr/bin/env python3
"""Apply the evaluation rule of Analysis/22 section 3.2 to the per-seed statistics (no GPU, no new statistics).

Input: one results/analysis/<folder>/stats.json per seed of the proposed model, each made by
    python scripts/run_stats.py <seed run> <10 baselines> --pairs <seed run>:<baseline>,... --family-holm --name ...
so that "p (Holm, family)" is the Holm adjustment across the ten baselines, endpoint by endpoint, within that seed.
Optional: the stats.json holding the comparisons with SegFormer-B2's second seed (--segformer2), which the rule
requires as well for SegFormer-B2 (both of its seeds must be beaten).

Rule, per baseline and endpoint (macro-F1 and 6-class accuracy are the primary endpoints; Dice and AUC reported):
  * "significantly better": Holm-adjusted p < .05 in at least 2 of the 3 seeds, and the mean difference > 0;
    for SegFormer-B2 also against its second seed in at least 2 of the 3 seeds;
  * otherwise "numerically higher, not significant" if the mean difference > .01 (1 point of accuracy),
    "numerically lower" if it is < -.01, else "comparable".

    python scripts/paper_rule_check.py --seeds P_A3_geometry_vs_baselines P_A3_geometry_s3026_vs_baselines \\
        P_A3_geometry_s4026_vs_baselines --segformer2 P_segformer_seed2_ablation_backbone --name P_rule_verdict
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASELINES = {
    "S01_yolov8s_seg_1024": "YOLOv8s-seg 1024 (the article's method)",
    "S02_yolov8s_seg_640": "YOLOv8s-seg 640",
    "S03_yolo11s_seg_1024": "YOLO11s-seg 1024",
    "S04_densenet121": "DenseNet-121 classifier",
    "S05_efficientnet_b4": "EfficientNet-B4 classifier",
    "S06_convnext_tiny": "ConvNeXt-Tiny classifier",
    "S07_unet_r34": "ResNet-34 U-Net",
    "S08_deeplabv3p_r34": "ResNet-34 DeepLabV3+",
    "S09_segformer_b2": "SegFormer-B2",
    "S10_m0_convnext_unet": "ConvNeXt U-Net (the backbone)",
}
SEGFORMER2 = "S09_segformer_b2_s3026"
ENDPOINTS = {"macro_f1": "Macro-F1", "accuracy_6class": "6-class accuracy", "dice_fractured": "Dice (all fractures)",
             "auc_fracture": "Fracture AUC"}
PRIMARY = ("macro_f1", "accuracy_6class")
ALPHA, MARGIN = 0.05, 0.01


def diff_of(r: dict) -> float:
    return float(r.get("diff", r.get("mean_diff", np.nan)))


def find(comps: dict, seed_prefix: str, baseline: str) -> dict | None:
    for k, v in comps.items():
        a, b = k.split(" vs ")
        if b == baseline and (seed_prefix is None or a == seed_prefix):
            return v.get("oof")
    return None


def verdict(diffs: list[float], sig: int, sig2: int | None) -> str:
    mean = float(np.mean(diffs))
    if sig >= 2 and mean > 0 and (sig2 is None or sig2 >= 2):
        return "significantly better"
    if mean > MARGIN:
        return "numerically higher, not significant"
    if mean < -MARGIN:
        return "numerically lower"
    return "comparable"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs=3, required=True, help="the three per-seed analysis folders")
    ap.add_argument("--segformer2", default="", help="analysis folder with '<seed run> vs S09_segformer_b2_s3026'")
    ap.add_argument("--name", required=True)
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args(argv)
    an = Path(a.results) / "analysis"
    seeds = [json.loads((an / f / "stats.json").read_text()) for f in a.seeds]
    seed_runs = [next(iter(s["comparisons"])).split(" vs ")[0] for s in seeds]
    sf2 = json.loads((an / a.segformer2 / "stats.json").read_text())["comparisons"] if a.segformer2 else {}
    rows, out = [], {"seed_runs": seed_runs, "rule": "Analysis/22 section 3.2", "baselines": {}}
    for b, label in BASELINES.items():
        rec = {}
        for ep in ENDPOINTS:
            per = [find(s["comparisons"], r, b) for s, r in zip(seeds, seed_runs)]
            if any(p is None or ep not in p for p in per):
                continue
            diffs = [diff_of(p[ep]) for p in per]
            ps = [float(p[ep]["p_holm_family"]) for p in per]
            sig = sum(p < ALPHA for p in ps)
            sig2 = ps2 = None
            if b == "S09_segformer_b2" and sf2:
                per2 = [find(sf2, r, SEGFORMER2) for r in seed_runs]
                if all(p is not None and ep in p for p in per2):
                    ps2 = [float(p[ep]["p"]) for p in per2]  # raw p: stricter Holm cannot make it significant
                    sig2 = sum(p < ALPHA for p in ps2)
                    rec[ep + "_vs_second_seed"] = {"diffs": [diff_of(p[ep]) for p in per2], "p_raw": ps2}
            v = verdict(diffs, sig, sig2)
            rec[ep] = {"diffs": diffs, "mean_diff": float(np.mean(diffs)), "p_holm_family": ps,
                       "seeds_significant": sig, "verdict": v}
            if ep in PRIMARY:
                rows.append((label, ENDPOINTS[ep], diffs, ps, sig, v))
        out["baselines"][b] = rec
    (an / a.name).mkdir(parents=True, exist_ok=True)
    (an / a.name / "verdict.json").write_text(json.dumps(out, indent=2))
    lines = [f"# Evaluation rule of Analysis/22 section 3.2 applied to {', '.join(seed_runs)}", "",
             "Out of fold, 1,043 femurs. Difference = proposed model − baseline, per seed (seed 2026, 3026, 4026). "
             "p = Holm across the ten baselines within the seed. Significantly better = p < .05 in at least 2 of 3 "
             "seeds and mean difference > 0 (SegFormer-B2: also against its second seed).", "",
             "| Baseline | Endpoint | Difference per seed | p (Holm) per seed | Seeds significant | Verdict |",
             "|---|---|---|---|---|---|"]
    for label, ep, diffs, ps, sig, v in rows:
        lines.append(f"| {label} | {ep} | {', '.join(f'{d:+.3f}' for d in diffs)} | "
                     f"{', '.join(f'{p:.3f}' for p in ps)} | {sig} of 3 | {v} |")
    (an / a.name / "verdict.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
