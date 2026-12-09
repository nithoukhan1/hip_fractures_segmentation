"""Every comparison table of the paper from the filed metrics.json files (no training, no new predictions).

Writes results/analysis/P_full_tables/tables.md and tables.json:
  1. out of fold (1,043 femurs): every metric for MaskGeo-Net (3 seeds, mean +- SD, seed ensemble) and the baselines;
  2. released test set (210 femurs): one model (mean of the 5 fold models) and five-fold ensemble;
  3. per-class recall and F1, out of fold;
  4. error types (detection, location, grade), out of fold and test ensemble;
  5. ablation chain with classification AND segmentation metrics.

Usage: python scripts/paper_full_tables.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "analysis" / "P_full_tables"

PROPOSED = ["A3_geometry", "A3_geometry_s3026", "A3_geometry_s4026"]
SEED_ENS = RES / "analysis" / "P_seed_ensemble_vs_baselines" / "stats.json"  # intervals of the derived run
BASELINES = [
    ("S01_yolov8s_seg_1024", "YOLOv8s-seg 1024 px (the article's method, retrained)"),
    ("S02_yolov8s_seg_640", "YOLOv8s-seg 640 px"),
    ("S03_yolo11s_seg_1024", "YOLO11s-seg 1024 px"),
    ("S04_densenet121", "DenseNet-121 classifier"),
    ("S05_efficientnet_b4", "EfficientNet-B4 classifier"),
    ("S06_convnext_tiny", "ConvNeXt-Tiny classifier"),
    ("S07_unet_r34", "ResNet-34 U-Net"),
    ("S08_deeplabv3p_r34", "ResNet-34 DeepLabV3+"),
    ("S09_segformer_b2", "SegFormer-B2, seed 2026"),
    ("S09_segformer_b2_s3026", "SegFormer-B2, seed 3026"),
    ("S10_m0_convnext_unet", "ConvNeXt U-Net (backbone)"),
    ("A1_m0_deletion", "ConvNeXt U-Net, second training"),
]
CHAIN = [
    ("S06_convnext_tiny", "1. ConvNeXt-Tiny classifier (no segmentation)"),
    ("S10_m0_convnext_unet", "2. + decoder and mask loss = ConvNeXt U-Net (backbone)"),
    ("A2_region", "3. + region pooling only"),
    ("A3G_geometry_no_region", "4. + region geometry only (no region pooling)"),
    ("A3_geometry", "5. + region pooling + region geometry = MaskGeo-Net (proposed, seed 2026)"),
    ("A4_hierarchy", "6. + location-then-grade hierarchy (extension)"),
    ("A5_shared_grade", "7. + shared grade trunk (extension)"),
    ("A6_slgnet", "8. + logit adjustment = full first design (extension)"),
]
METRICS = [  # key, header, kind (frac = 3 decimals, pct = percent)
    ("auc_fracture", "AUC", "frac"), ("fracture_sensitivity", "Sensitivity", "frac"),
    ("fracture_specificity", "Specificity", "frac"), ("accuracy_6class", "6-class accuracy", "pct"),
    ("macro_f1", "Macro-F1", "frac"), ("kappa", "Kappa", "frac"), ("balanced_accuracy", "Balanced accuracy", "frac"),
    ("garden12_recall", "Garden I-II recall", "frac"), ("dice_fractured_mean", "Dice (all fractures)", "frac"),
    ("dice_detected_mean", "Dice (detected)", "frac"), ("iou_fractured_mean", "IoU (all fractures)", "frac"),
]
CLASS_CODES = [("NF", "No fracture"), ("2AB", "Neck Garden I-II"), ("2CD", "Neck Garden III-IV"),
               ("3AB", "Pertroch. Evans I-II"), ("3CDE", "Pertroch. Evans III-V"), ("4", "Subtrochanteric")]
NO_MASK = {"S04_densenet121", "S05_efficientnet_b4", "S06_convnext_tiny"}


def load(run: str) -> dict:
    return json.loads((RES / run / "metrics.json").read_text())


def fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    return f"{100 * v:.1f}%" if kind == "pct" else f"{v:.3f}"


def row(name: str, part: dict, run: str = "") -> list[str]:
    out = [name]
    for key, _, kind in METRICS:
        v = part.get(key)
        if run in NO_MASK and key.startswith(("dice", "iou")):
            v = None
        out.append(fmt(v, kind))
    return out


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def mean_sd_row(name: str, parts: list[dict]) -> list[str]:
    out = [name]
    for key, _, kind in METRICS:
        vals = [p[key] for p in parts if p.get(key) is not None]
        m, s = st.mean(vals), st.stdev(vals)
        out.append(f"{100 * m:.1f}% ± {100 * s:.1f}" if kind == "pct" else f"{m:.3f} ± {s:.3f}")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    header = ["Model"] + [h for _, h, _ in METRICS]
    data: dict = {}
    md = ["# Every comparison table of the paper (MaskGeo-Net)", "",
          "Built by `scripts/paper_full_tables.py` from each run's `metrics.json`. Decisions at each run's own "
          "out-of-fold Youden threshold. Dice (all fractures): a missed fracture counts 0. Dice (detected): the "
          "article's definition, only fractures the model found. Classifiers have no outline, so no Dice.", ""]

    for part, title, n in (("oof", "Table A. Out of fold (1,043 femurs, five-fold cross-validation)", 1043),
                           ("test_models_mean", "Table B1. Released test set, one model (mean of the 5 fold models)", 210),
                           ("test_ensemble", "Table B2. Released test set, five-fold ensemble", 210)):
        rows, seeds = [], []
        for i, r in enumerate(PROPOSED):
            p = load(r)[part]
            seeds.append(p)
            rows.append(row(f"MaskGeo-Net, seed {('2026', '3026', '4026')[i]}", p))
            data.setdefault(part, {})[r] = {k: p.get(k) for k, _, _ in METRICS}
        rows.append([f"**{c}**" for c in mean_sd_row("MaskGeo-Net, mean ± SD of 3 seeds", seeds)])
        if part != "test_models_mean":
            iv = json.loads(SEED_ENS.read_text())["intervals"]["A3_geometry_seed_ensemble"][part]
            se = {k: v["estimate"] for k, v in iv.items() if isinstance(v, dict) and "estimate" in v}
            rows.append(row("MaskGeo-Net, three-seed ensemble (secondary)", se))
            data[part]["seed_ensemble"] = {k: se.get(k) for k, _, _ in METRICS}
        for r, name in BASELINES:
            p = load(r)[part]
            rows.append(row(name, p, r))
            data[part][r] = {k: p.get(k) for k, _, _ in METRICS}
        md += [f"## {title}", "", table(header, rows), ""]
        if part == "test_models_mean":
            md += ["The article's own published row on this test set: AUC 0.981, 6-class accuracy 86.19%, "
                   "Dice 0.77 (one selected run of six; mean of its six runs: AUC 0.986, accuracy 84.4%).", ""]

    # per-class, out of fold
    hdr = ["Model"] + [f"{lab} recall / F1" for _, lab in CLASS_CODES]
    rows = []
    for r, name in [(PROPOSED[0], "MaskGeo-Net, seed 2026"), (PROPOSED[1], "MaskGeo-Net, seed 3026"),
                    (PROPOSED[2], "MaskGeo-Net, seed 4026")] + BASELINES:
        pc = load(r)["oof"]["per_class"]
        rows.append([name] + [f"{pc[c]['recall']:.2f} / {pc[c]['f1']:.2f}" for c, _ in CLASS_CODES])
    sup = load(PROPOSED[0])["oof"]["per_class"]
    md += ["## Table C. Per-class recall and F1, out of fold", "",
           "Femurs per class: " + ", ".join(f"{lab} {sup[c]['support']}" for c, lab in CLASS_CODES) + ".", "",
           table(hdr, rows), ""]

    # error types
    rows = []
    for r, name in [(PROPOSED[0], "MaskGeo-Net, seed 2026"), (PROPOSED[1], "MaskGeo-Net, seed 3026"),
                    (PROPOSED[2], "MaskGeo-Net, seed 4026")] + BASELINES:
        m = load(r)
        eo, et = m["oof"]["errors"], m["test_ensemble"]["errors"]
        rows.append([name, f"{sum(eo.values())}", f"{eo['detection']} / {eo['location']} / {eo['grade']}",
                     f"{sum(et.values())}", f"{et['detection']} / {et['location']} / {et['grade']}"])
    md += ["## Table D. Error types (detection = fracture missed or invented; location = wrong place; "
           "grade = right place, wrong grade)", "",
           table(["Model", "Errors, out of fold", "Detection / location / grade", "Errors, test ensemble",
                  "Detection / location / grade"], rows),
           "", "The article's final model on the test set: 29 errors = 8 detection / 6 location / 15 grade.", ""]

    # ablation chain with segmentation metrics
    rows = []
    for r, name in CHAIN:
        p = load(r)["oof"]
        rows.append(row(name, p, r))
        data.setdefault("chain", {})[r] = {k: p.get(k) for k, _, _ in METRICS}
    md += ["## Table E. Ablation chain, out of fold, seed 2026 (classification and segmentation metrics)", "",
           table(header, rows), ""]

    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (OUT / "tables.json").write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", OUT / "tables.md")


if __name__ == "__main__":
    main()
