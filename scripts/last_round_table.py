"""Tables of the last round (Analysis/30 sections 5 and 7; results in Analysis/32), from filed runs only.

Reads each run's metrics.json and the paired statistics written by
  python scripts/run_stats.py S10_m0_convnext_unet A3_geometry S10_selfpretrain A3_selfpretrain S10_elr A3_elr \
      --pairs A3_selfpretrain:S10_m0_convnext_unet,A3_elr:S10_m0_convnext_unet,A3_selfpretrain:S10_selfpretrain,\
A3_elr:S10_elr,A3_selfpretrain:A3_geometry,A3_elr:A3_geometry,S10_selfpretrain:S10_m0_convnext_unet,\
S10_elr:S10_m0_convnext_unet --name P_last_round_vs_backbone
and writes results/analysis/P_last_round_table/last_round.md and last_round.json:
  1. the stage-1 pass rule of Analysis/30 section 7, criterion by criterion, for each arm:
     (1) macro-F1 >= .850; (2) better than the original backbone, p < .05 after Holm across the two arms, positive;
     (3) at least +.010 above the backbone trained with the same recipe; (4) accuracy >= 88.4 % and Dice >= .767;
  2. every standard metric out of fold and on the test set (one model per fold, ensemble), ranked by macro-F1, best
     value in bold: both arms, their recipe-matched backbones, MaskGeo-Net seed 2026 and the backbone seed 2026;
  3. what each recipe did to each model (difference from the same model without the recipe).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_full_tables import METRICS, fmt, load, model_table, table, values  # noqa: E402
from push_round_table import holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "analysis" / "P_last_round_table"
STATS = RES / "analysis" / "P_last_round_vs_backbone" / "stats.json"
BACKBONE, PROPOSED = "S10_m0_convnext_unet", "A3_geometry"
ARMS = [("selfpretrain", "Self-supervised pre-training", "A3_selfpretrain", "S10_selfpretrain"),
        ("elr", "Early-learning regularisation", "A3_elr", "S10_elr")]
NAMES = {"A3_geometry": "MaskGeo-Net (proposed), seed 2026", "S10_m0_convnext_unet": "ConvNeXt U-Net (backbone), seed 2026",
         "A3_selfpretrain": "MaskGeo-Net + self-supervised pre-training",
         "S10_selfpretrain": "Backbone + self-supervised pre-training",
         "A3_elr": "MaskGeo-Net + early-learning regularisation", "S10_elr": "Backbone + early-learning regularisation"}
PARTS = (("oof", "Out of fold"), ("test_single", "Test, one model per fold (mean of five)"),
         ("test_ensemble", "Test, five-model ensemble"))
RULE_F1, RULE_P, RULE_MARGIN, RULE_ACC, RULE_DICE = 0.850, 0.05, 0.010, 0.884, 0.767


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    comp = json.loads(STATS.read_text())["comparisons"]
    ps = [comp[f"{a3} vs {BACKBONE}"]["oof"]["macro_f1"]["p"] for _, _, a3, _ in ARMS]
    ph = holm(ps)
    data = {"rule": {"macro_f1_min": RULE_F1, "p_max": RULE_P, "margin_over_same_recipe_backbone": RULE_MARGIN,
                     "accuracy_min": RULE_ACC, "dice_min": RULE_DICE}, "arms": {}}
    md = ["# The last round: results against the pass rule fixed in advance (Analysis/30 section 7)", "",
          "Built by `scripts/last_round_table.py` from the filed runs and `results/analysis/P_last_round_vs_backbone/`. "
          "Out of fold = 1,043 femurs, five folds grouped by x-ray, seed 2026; test = the released 210 femurs. "
          "Decisions at each run's own out-of-fold Youden threshold.", "",
          "**How to read:** model tables are ranked by macro-F1, best first; the best value of each column is in **bold**.",
          "", "## 1. Stage 1, criterion by criterion", ""]
    rows = []
    for (key, label, a3, s10), p_h in zip(ARMS, ph):
        o, os_ = load(a3)["oof"], load(s10)["oof"]
        c = comp[f"{a3} vs {BACKBONE}"]["oof"]["macro_f1"]
        margin = o["macro_f1"] - os_["macro_f1"]
        checks = {"macro_f1": o["macro_f1"] >= RULE_F1, "p_vs_backbone": p_h < RULE_P and c["diff"] > 0,
                  "margin_same_recipe": margin >= RULE_MARGIN,
                  "accuracy_and_dice": o["accuracy_6class"] >= RULE_ACC and o["dice_fractured_mean"] >= RULE_DICE}
        passed = all(checks.values())
        data["arms"][key] = {"run": a3, "same_recipe_backbone": s10, "macro_f1": o["macro_f1"],
                             "diff_vs_backbone": c["diff"], "p": c["p"], "p_holm": p_h,
                             "margin_over_same_recipe_backbone": margin, "accuracy": o["accuracy_6class"],
                             "dice": o["dice_fractured_mean"], "checks": checks, "passes": passed}
        yn = {True: "yes", False: "**no**"}
        rows.append([label, f"{o['macro_f1']:.3f} {yn[checks['macro_f1']]}",
                     f"{c['diff']:+.3f}, p = {c['p']:.3f} (Holm {p_h:.3f}) {yn[checks['p_vs_backbone']]}",
                     f"{margin:+.3f} {yn[checks['margin_same_recipe']]}",
                     f"{100 * o['accuracy_6class']:.1f}% / {o['dice_fractured_mean']:.3f} {yn[checks['accuracy_and_dice']]}",
                     "**PASSES**" if passed else "**FAILS**"])
    md += [table(["Arm (MaskGeo-Net run)", "1. Macro-F1 >= .850", "2. Against the original backbone",
                  "3. Over the same-recipe backbone (>= +.010)", "4. Accuracy >= 88.4% and Dice >= .767", "Stage 1"],
                 rows), ""]
    for part, title in PARTS:
        ents = []
        for run in ("A3_geometry", "S10_m0_convnext_unet", "A3_selfpretrain", "S10_selfpretrain", "A3_elr", "S10_elr"):
            m = load(run)
            src = m.get("test_models_mean" if part == "test_single" else part) or {}
            if not src:
                continue
            ents.append((NAMES[run], values(src, run), None))
        if ents:
            md += [f"## 2{'abc'[[p for p, _ in PARTS].index(part)]}. {title}", "", model_table(ents), ""]
    md += ["## 3. What each recipe did to each model (out of fold, same model without the recipe = 0)", ""]
    rr = []
    for key, label, a3, s10 in ARMS:
        for run, base in ((a3, PROPOSED), (s10, BACKBONE)):
            c = comp[f"{run} vs {base}"]["oof"]
            rr.append([label, NAMES[base].split(",")[0], f"{c['macro_f1']['diff']:+.3f} (p = {c['macro_f1']['p']:.3f})",
                       f"{100 * c['accuracy_6class']['diff']:+.1f} points (p = {c['accuracy_6class']['p']:.3f})",
                       f"{c['dice_fractured']['mean_diff']:+.3f} (p = {c['dice_fractured']['p']:.3f})"])
    md += [table(["Recipe", "Model", "Macro-F1", "Accuracy", "Dice (all fractures)"], rr), ""]
    data["metric_keys"] = [k for k, _, _ in METRICS]
    (OUT / "last_round.md").write_text("\n".join(md) + "\n")
    (OUT / "last_round.json").write_text(json.dumps(data, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
