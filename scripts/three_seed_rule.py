#!/usr/bin/env python3
"""The evaluation rule of Analysis/22 section 3.2, with three seeds of the backbone and of SegFormer-B2 (Analysis/28
sections 5 and 7; results in Analysis/29). No GPU, no new statistics: it reads three per-seed stats.json files.

Each per-seed file compares one seed of MaskGeo-Net with the ten baselines, Holm-adjusted across the ten
("p (Holm, family)", scripts/run_stats.py --family-holm). The backbone and SegFormer-B2 are seed-matched: MaskGeo-Net
seed 2026 against their seed-2026 runs, seed 3026 against their seed-3026 runs, seed 4026 against their seed-4026
runs; the other eight baselines have one trained copy each.

Rule, per baseline and endpoint (macro-F1 and 6-class accuracy primary; Dice reported):
  * "significantly better": Holm-adjusted p < .05 in at least 2 of the 3 seeds, and the mean difference > 0;
  * otherwise "numerically higher, not significant" if the mean difference > .01, "numerically lower" if < -.01,
    else "comparable".

    python scripts/three_seed_rule.py --seeds P_A3_geometry_vs_baselines P_three_seed_s3026_vs_baselines \\
        P_three_seed_s4026_vs_baselines --name P_three_seed_rule_verdict
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASELINES = {  # base name -> full name; seed-matched runs start with the base name
    "S01_yolov8s_seg_1024": "YOLOv8s-seg 1024 (the article's method)",
    "S02_yolov8s_seg_640": "YOLOv8s-seg 640",
    "S03_yolo11s_seg_1024": "YOLO11s-seg 1024",
    "S04_densenet121": "DenseNet-121 classifier",
    "S05_efficientnet_b4": "EfficientNet-B4 classifier",
    "S06_convnext_tiny": "ConvNeXt-Tiny classifier",
    "S07_unet_r34": "ResNet-34 U-Net",
    "S08_deeplabv3p_r34": "ResNet-34 DeepLabV3+",
    "S09_segformer_b2": "SegFormer-B2 (seed-matched, three seeds)",
    "S10_m0_convnext_unet": "ConvNeXt U-Net, the backbone (seed-matched, three seeds)",
}
ENDPOINTS = {"macro_f1": "Macro-F1", "accuracy_6class": "6-class accuracy", "dice_fractured": "Dice (all fractures)"}
ALPHA, MARGIN = 0.05, 0.01


def base_of(run: str) -> str | None:
    for b in sorted(BASELINES, key=len, reverse=True):
        if run == b or run.startswith(b + "_s"):
            return b
    return None


def verdict(diffs, sig):
    mean = float(np.mean(diffs))
    if sig >= 2 and mean > 0:
        return "significantly better"
    if mean > MARGIN:
        return "numerically higher, not significant"
    if mean < -MARGIN:
        return "numerically lower"
    return "comparable"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs=3, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args(argv)
    an = Path(a.results) / "analysis"
    rows: dict = {b: {e: [] for e in ENDPOINTS} for b in BASELINES}
    seed_runs = []
    for folder in a.seeds:
        comps = json.loads((an / folder / "stats.json").read_text())["comparisons"]
        for key, v in comps.items():
            run_a, run_b = key.split(" vs ")
            if run_a not in seed_runs:
                seed_runs.append(run_a)
            b = base_of(run_b)
            if b is None:
                continue
            for e in ENDPOINTS:
                r = v["oof"].get(e)
                if r is None:
                    continue
                d = float(r.get("diff", r.get("mean_diff", np.nan)))
                p = r.get("p_holm_family", r.get("p"))
                rows[b][e].append({"seed_run": run_a, "baseline_run": run_b, "diff": d, "p_holm_family": p})
    out, md = {}, [f"# Three-seed verdict (rule of Analysis/22 section 3.2; seed-matched backbone and SegFormer-B2)", "",
                   f"Seeds of MaskGeo-Net: {', '.join(seed_runs)}. Significant = Holm across the ten baselines, "
                   f"p < {ALPHA}, in at least 2 of 3 seeds, with a positive mean difference.", "",
                   "| Baseline | Endpoint | Difference per seed | Holm p per seed | Mean difference | Verdict |",
                   "|---|---|---|---|---|---|"]
    for b, name in BASELINES.items():
        out[b] = {}
        for e, ename in ENDPOINTS.items():
            lst = rows[b][e]
            if len(lst) != 3:
                continue
            diffs = [x["diff"] for x in lst]
            sig = sum(1 for x in lst if x["p_holm_family"] is not None and x["p_holm_family"] < ALPHA and x["diff"] > 0)
            primary = e != "dice_fractured"
            v = verdict(diffs, sig) if primary else "reported (not a primary endpoint)"
            out[b][e] = {"per_seed": lst, "mean_diff": float(np.mean(diffs)), "n_significant": sig, "verdict": v}
            fmt = (lambda d: f"{d * 100:+.1f} pts") if e == "accuracy_6class" else (lambda d: f"{d:+.3f}")
            ps = ", ".join("–" if x["p_holm_family"] is None else f"{x['p_holm_family']:.3f}" for x in lst)
            md.append(f"| {name} | {ename} | {', '.join(fmt(d) for d in diffs)} | {ps} | {fmt(float(np.mean(diffs)))} | "
                      f"{v} |")
    dest = an / a.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "verdict.json").write_text(json.dumps({"seed_runs": seed_runs, "baselines": out}, indent=2) + "\n")
    (dest / "verdict.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
