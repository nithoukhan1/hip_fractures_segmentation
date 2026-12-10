"""Every comparison table of the paper from the filed metrics.json files (no training, no new predictions).

Writes results/analysis/P_full_tables/tables.md and tables.json:
  1. out of fold (1,043 femurs): every metric for MaskGeo-Net (3 seeds, mean +- SD, seed ensemble) and the baselines;
  2. released test set (210 femurs): one model (mean of the 5 fold models) and five-fold ensemble;
  3. per-class recall and F1, out of fold;
  4. error types (detection, location, grade), out of fold and test ensemble;
  5. ablation chain with classification AND segmentation metrics.

Reading aids (Step 54, the person's request): in every table the best value of each column is in bold (ties too;
lowest is best for error counts), and the model tables are sorted by rank on the primary endpoint, macro-F1, from
best to worst, with a Rank column. The ablation chain keeps its build-up order (bold still marks the best value).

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
    ("S09_segformer_b2_s4026", "SegFormer-B2, seed 4026"),
    ("S10_m0_convnext_unet", "ConvNeXt U-Net (backbone), seed 2026"),
    ("S10_m0_convnext_unet_s3026", "ConvNeXt U-Net (backbone), seed 3026"),
    ("S10_m0_convnext_unet_s4026", "ConvNeXt U-Net (backbone), seed 4026"),
    ("A1_m0_deletion", "ConvNeXt U-Net, seed 2026, second training"),
]
# three-seed groups of the two strongest baselines (Step 57, Analysis/29): mean +- SD rows and seed ensembles
SEEDED = [("ConvNeXt U-Net (backbone)", ["S10_m0_convnext_unet", "S10_m0_convnext_unet_s3026",
                                          "S10_m0_convnext_unet_s4026"], "S10_backbone_seed_ensemble"),
          ("SegFormer-B2", ["S09_segformer_b2", "S09_segformer_b2_s3026", "S09_segformer_b2_s4026"],
           "S09_segformer_seed_ensemble")]
THREE_SEED_ENS = RES / "analysis" / "P_three_seed_ensembles" / "stats.json"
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


def values(part: dict, run: str = "") -> list:
    out = []
    for key, _, kind in METRICS:
        v = part.get(key)
        if run in NO_MASK and key.startswith(("dice", "iou")):
            v = None
        out.append(None if (v is None or (isinstance(v, float) and v != v)) else v)
    return out


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def bold_best(cells: list[list[str]], raws: list[list], lower_better: set[int] = frozenset()) -> list[list[str]]:
    """Bold the best raw value of each column (ties included); a column index in lower_better is best when lowest."""
    out = [list(r) for r in cells]
    for j in range(len(raws[0]) if raws else 0):
        col = [r[j] for r in raws if r[j] is not None]
        if not col:
            continue
        best = min(col) if j in lower_better else max(col)
        for i, r in enumerate(raws):
            if r[j] is not None and abs(r[j] - best) < 1e-9:
                out[i][j] = f"**{out[i][j]}**"
    return out


MF1 = [k for k, _, _ in METRICS].index("macro_f1")


def model_table(entries: list[tuple[str, list, list[str] | None]], rank: bool = True) -> str:
    """entries: (name, raw values in METRICS order, preformatted cells or None). Rounded values decide ties, so two
    numbers that print the same are both bold."""
    if rank:
        entries = sorted(entries, key=lambda e: -(e[1][MF1] if e[1][MF1] is not None else -1))
    rounded = [[None if v is None else round(v * 1000 if k == "pct" else v, 3)
                for v, (_, _, k) in zip(e[1], METRICS)] for e in entries]
    cells = [e[2] if e[2] is not None else [fmt(v, k) for v, (_, _, k) in zip(e[1], METRICS)] for e in entries]
    cells = bold_best(cells, rounded)
    header = (["Rank"] if rank else []) + ["Model"] + [h for _, h, _ in METRICS]
    rows = [([str(i + 1)] if rank else []) + [e[0]] + c for i, (e, c) in enumerate(zip(entries, cells))]
    return table(header, rows)


def mean_sd(parts: list[dict]) -> tuple[list, list[str]]:
    raw, cells = [], []
    for key, _, kind in METRICS:
        vals = [p[key] for p in parts if p.get(key) is not None]
        m, s = st.mean(vals), st.stdev(vals)
        raw.append(m)
        cells.append(f"{100 * m:.1f}% ± {100 * s:.1f}" if kind == "pct" else f"{m:.3f} ± {s:.3f}")
    return raw, cells


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    md = ["# Every comparison table of the paper (MaskGeo-Net)", "",
          "Built by `scripts/paper_full_tables.py` from each run's `metrics.json`. Decisions at each run's own "
          "out-of-fold Youden threshold. Dice (all fractures): a missed fracture counts 0. Dice (detected): the "
          "article's definition, only fractures the model found. Classifiers have no outline, so no Dice.", "",
          "**How to read:** rows are ranked by macro-F1 (the primary endpoint), best first. The best value of each "
          "column is in **bold** (ties too; for error counts the lowest). The ablation chain keeps its build-up "
          "order.", ""]

    for part, title in (("oof", "Table A. Out of fold (1,043 femurs, five-fold cross-validation)"),
                        ("test_models_mean", "Table B1. Released test set, one model (mean of the 5 fold models)"),
                        ("test_ensemble", "Table B2. Released test set, five-fold ensemble")):
        entries, seeds = [], []
        for i, r in enumerate(PROPOSED):
            p = load(r)[part]
            seeds.append(p)
            entries.append((f"MaskGeo-Net, seed {('2026', '3026', '4026')[i]}", values(p), None))
            data.setdefault(part, {})[r] = {k: p.get(k) for k, _, _ in METRICS}
        raw, cells = mean_sd(seeds)
        entries.append(("MaskGeo-Net, mean ± SD of 3 seeds", raw, cells))
        if part != "test_models_mean":
            iv = json.loads(SEED_ENS.read_text())["intervals"]["A3_geometry_seed_ensemble"][part]
            se = {k: v["estimate"] for k, v in iv.items() if isinstance(v, dict) and "estimate" in v}
            entries.append(("MaskGeo-Net, three-seed ensemble (secondary)", values(se), None))
            data[part]["seed_ensemble"] = {k: se.get(k) for k, _, _ in METRICS}
        for r, name in BASELINES:
            p = load(r)[part]
            entries.append((name, values(p, r), None))
            data[part][r] = {k: p.get(k) for k, _, _ in METRICS}
        for gname, runs, ens in SEEDED:
            raw, cells = mean_sd([load(r)[part] for r in runs])
            entries.append((f"{gname}, mean ± SD of 3 seeds", raw, cells))
            data[part][f"{gname} mean"] = dict(zip([k for k, _, _ in METRICS], raw))
            if part != "test_models_mean":
                iv = json.loads(THREE_SEED_ENS.read_text())["intervals"][ens][part]
                se = {k: v["estimate"] for k, v in iv.items() if isinstance(v, dict) and "estimate" in v}
                entries.append((f"{gname}, three-seed ensemble (secondary)", values(se), None))
                data[part][ens] = {k: se.get(k) for k, _, _ in METRICS}
        md += [f"## {title}", "", model_table(entries), ""]
        if part == "test_models_mean":
            md += ["The article's own published row on this test set: AUC 0.981, 6-class accuracy 86.19%, "
                   "Dice 0.77 (one selected run of six; mean of its six runs: AUC 0.986, accuracy 84.4%).", ""]

    named = [(PROPOSED[0], "MaskGeo-Net, seed 2026"), (PROPOSED[1], "MaskGeo-Net, seed 3026"),
             (PROPOSED[2], "MaskGeo-Net, seed 4026")] + BASELINES

    # per-class, out of fold: ranked by macro-F1; bold = best F1 of the class (recall / F1 shown)
    items = []
    for r, name in named:
        m = load(r)["oof"]
        pc = m["per_class"]
        items.append((m["macro_f1"], name, [f"{pc[c]['recall']:.2f} / {pc[c]['f1']:.2f}" for c, _ in CLASS_CODES],
                      [round(pc[c]["f1"], 2) for c, _ in CLASS_CODES]))
    items.sort(key=lambda t: -t[0])
    cells = bold_best([it[2] for it in items], [it[3] for it in items])
    rows = [[str(i + 1), it[1]] + c for i, (it, c) in enumerate(zip(items, cells))]
    sup = load(PROPOSED[0])["oof"]["per_class"]
    md += ["## Table C. Per-class recall and F1, out of fold", "",
           "Femurs per class: " + ", ".join(f"{lab} {sup[c]['support']}" for c, lab in CLASS_CODES) + ". "
           "Ranked by macro-F1; bold = the best F1 of that class.", "",
           table(["Rank", "Model"] + [f"{lab} recall / F1" for _, lab in CLASS_CODES], rows), ""]

    # error types: ranked by out-of-fold errors, fewest first; bold = fewest
    items = []
    for r, name in named:
        m = load(r)
        eo, et = m["oof"]["errors"], m["test_ensemble"]["errors"]
        raw = [sum(eo.values()), eo["detection"], eo["location"], eo["grade"],
               sum(et.values()), et["detection"], et["location"], et["grade"]]
        items.append((name, raw))
    items.sort(key=lambda t: t[1][0])
    cells = bold_best([[str(v) for v in it[1]] for it in items], [it[1] for it in items], set(range(8)))
    rows = [[str(i + 1), it[0]] + c for i, (it, c) in enumerate(zip(items, cells))]
    md += ["## Table D. Error types (detection = fracture missed or invented; location = wrong place; "
           "grade = right place, wrong grade)", "", "Ranked by out-of-fold errors, fewest first; bold = fewest.", "",
           table(["Rank", "Model", "Errors, out of fold", "Detection", "Location", "Grade", "Errors, test ensemble",
                  "Detection", "Location", "Grade"], rows),
           "", "The article's final model on the test set: 29 errors = 8 detection / 6 location / 15 grade.", ""]

    # ablation chain with segmentation metrics (build-up order kept)
    entries = []
    for r, name in CHAIN:
        p = load(r)["oof"]
        entries.append((name, values(p, r), None))
        data.setdefault("chain", {})[r] = {k: p.get(k) for k, _, _ in METRICS}
    md += ["## Table E. Ablation chain, out of fold, seed 2026 (classification and segmentation metrics)", "",
           "Build-up order kept; bold = best value of each column.", "",
           model_table(entries, rank=False), ""]

    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (OUT / "tables.json").write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", OUT / "tables.md")


if __name__ == "__main__":
    main()
