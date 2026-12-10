"""Tables of the push round (Analysis/26 section 9, results in Analysis/27), from filed runs only.

Reads each run's metrics.json and the paired statistics written by
  python scripts/run_stats.py S10_m0_convnext_unet A3_geometry A3A_attention_pool A3S_shape_encoder A3_geometry_1152 \
      A3_geometry_e100 --pairs <each candidate>:S10_m0_convnext_unet,<each candidate>:A3_geometry --name P_push_round_vs_backbone
and writes results/analysis/P_push_round_table/push_round.md and push_round.json:
  1. the stage-1 pass rule of Analysis/26 section 9.4, criterion by criterion, for every candidate;
  2. every standard metric out of fold and on the released test set, ranked by macro-F1, best value in bold
     (MaskGeo-Net's three seeds, the candidates, the backbone and SegFormer-B2 for context);
  3. per-class F1 out of fold, ranked by macro-F1, best in bold;
  4. the oracle test (true outline given at test time): how much each model gains from a perfect outline;
  5. paired comparisons of each candidate with MaskGeo-Net seed 2026, Holm-adjusted across the candidates.

Usage: python scripts/push_round_table.py                 (push round, Analysis/27)
       python scripts/push_round_table.py --round final   (final round, Analysis/29: rule of Analysis/28 section 7,
              the same four criteria; statistics in results/analysis/P_final_round_vs_backbone/)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_full_tables import CLASS_CODES, METRICS, bold_best, fmt, load, model_table, table, values  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "analysis" / "P_push_round_table"
STATS = RES / "analysis" / "P_push_round_vs_backbone" / "stats.json"

BACKBONE = "S10_m0_convnext_unet"
PROPOSED = "A3_geometry"
CANDIDATES = [
    ("A3A_attention_pool", "MaskGeo-Net + mask-guided attention pooling"),
    ("A3S_shape_encoder", "MaskGeo-Net + outline-shape encoder"),
    ("A3_geometry_1152", "MaskGeo-Net at 768 × 1152 input"),
    ("A3_geometry_e100", "MaskGeo-Net trained 100 epochs"),
]
CONTEXT = [
    ("A3_geometry", "MaskGeo-Net (proposed), seed 2026"),
    ("A3_geometry_s3026", "MaskGeo-Net (proposed), seed 3026"),
    ("A3_geometry_s4026", "MaskGeo-Net (proposed), seed 4026"),
    ("S10_m0_convnext_unet", "ConvNeXt U-Net (backbone)"),
    ("S09_segformer_b2", "SegFormer-B2, seed 2026"),
]
# Stage 1 of Analysis/26 section 9.4, fixed before the runs.
RULE_F1, RULE_P, RULE_DICE = 0.850, 0.05, 0.767


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run_max = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run_max
    return out


ROUNDS = {
    "push": dict(out="P_push_round_table", stats="P_push_round_vs_backbone", stem="push_round",
                 title="The push round", rule="Analysis/26 section 9.4", candidates=CANDIDATES, context=CONTEXT),
    "final": dict(out="P_final_round_table", stats="P_final_round_vs_backbone", stem="final_round",
                  title="The final round", rule="Analysis/28 section 7",
                  candidates=[("A3D_dysample", "MaskGeo-Net + DySample upsampling"),
                              ("A3F_dual_encoder", "MaskGeo-Net + SegFormer encoder (dual encoder)")],
                  context=CONTEXT),
}


def main() -> None:
    import argparse

    global OUT, STATS, CANDIDATES, CONTEXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=sorted(ROUNDS), default="push")
    cfg = ROUNDS[ap.parse_args().round]
    OUT, STATS = RES / "analysis" / cfg["out"], RES / "analysis" / cfg["stats"] / "stats.json"
    CANDIDATES, CONTEXT = cfg["candidates"], cfg["context"]
    stem = cfg["stem"]
    OUT.mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS.read_text())
    comp, iv = stats["comparisons"], stats["intervals"]
    backbone = load(BACKBONE)["oof"]
    acc_bar = backbone["accuracy_6class"]
    data: dict = {"rule": {"macro_f1_min": RULE_F1, "p_max": RULE_P, "accuracy_min": acc_bar, "dice_min": RULE_DICE}}
    md = [f"# {cfg['title']}: results against the pass rule fixed in advance", "",
          "Built by `scripts/push_round_table.py` from the filed runs and the paired statistics in "
          f"`results/analysis/{cfg['stats']}/`. Out of fold = 1,043 femurs, five-fold cross-validation "
          "grouped by x-ray; test = the released 210 femurs. Decisions at each run's own out-of-fold Youden threshold.",
          "", "**How to read:** model tables are ranked by macro-F1 (the primary endpoint), best first; the best value "
          "of each column is in **bold** (ties too).", ""]

    # 1. Stage-1 verdicts
    rows, verdicts = [], {}
    for run, name in CANDIDATES:
        o = load(run)["oof"]
        c = comp[f"{run} vs {BACKBONE}"]["oof"]["macro_f1"]
        ci = iv[run]["oof"]["macro_f1"]
        checks = {
            "macro_f1": o["macro_f1"] >= RULE_F1,
            "p_vs_backbone": c["p"] < RULE_P and c["diff"] > 0,
            "accuracy": round(o["accuracy_6class"], 6) >= round(acc_bar, 6),
            "dice": o["dice_fractured_mean"] >= RULE_DICE,
        }
        passed = all(checks.values())
        verdicts[run] = {"name": name, "macro_f1": o["macro_f1"], "ci": [ci["lo"], ci["hi"]],
                         "diff_vs_backbone": c["diff"], "p_vs_backbone": c["p"],
                         "accuracy": o["accuracy_6class"], "dice": o["dice_fractured_mean"],
                         "checks": checks, "passes_stage1": passed, "close_enough_for_round2": o["macro_f1"] >= 0.840}
        yn = lambda b: "yes" if b else "**no**"  # noqa: E731
        rows.append([name, f"{o['macro_f1']:.3f} ({ci['lo']:.3f}–{ci['hi']:.3f})", yn(checks["macro_f1"]),
                     f"{c['diff']:+.3f}, p = {c['p']:.2f}", yn(checks["p_vs_backbone"]),
                     f"{100 * o['accuracy_6class']:.1f}%", yn(checks["accuracy"]),
                     f"{o['dice_fractured_mean']:.3f}", yn(checks["dice"]), "passes" if passed else "**fails**"])
    data["stage1"] = verdicts
    md += [f"## Table 1. Stage 1 of the pass rule ({cfg['rule']}), seed 2026", "",
           f"A candidate passes only if all four hold: macro-F1 ≥ {RULE_F1:.3f}; paired randomisation test against the "
           f"backbone (whole x-rays swapped) p < {RULE_P}; 6-class accuracy ≥ {100 * acc_bar:.1f}% (the backbone's); "
           f"Dice (all fractures) ≥ {RULE_DICE:.3f}. A second round is allowed only if a candidate reaches macro-F1 "
           "≥ .840.", "",
           table(["Candidate", "Macro-F1 (95% interval)", "≥ .850?", "Difference vs backbone", "p < .05?",
                  "6-class accuracy", f"≥ {100 * acc_bar:.1f}%?", "Dice (all fractures)", "≥ .767?", "Stage 1"], rows),
           ""]

    # 2. Every metric, ranked
    all_runs = CONTEXT + CANDIDATES
    for part, title in (("oof", "Table 2. Out of fold (1,043 femurs): every standard metric"),
                        ("test_models_mean", "Table 3. Released test set, one model (mean of the 5 fold models)"),
                        ("test_ensemble", "Table 4. Released test set, five-fold ensemble")):
        entries = [(name, values(load(run)[part], run), None) for run, name in all_runs]
        data[part] = {name: dict(zip([k for k, _, _ in METRICS], v)) for name, v, _ in entries}
        md += [f"## {title}", "", model_table(entries), ""]

    # 3. Per-class F1
    entries = []
    for run, name in all_runs:
        o = load(run)["oof"]
        entries.append((name, o["macro_f1"], [o["per_class"][c]["f1"] for c, _ in CLASS_CODES]))
    entries.sort(key=lambda e: -e[1])
    raws = [[round(e[1], 3)] + [round(v, 3) for v in e[2]] for e in entries]
    cells = bold_best([[f"{e[1]:.3f}"] + [f"{v:.3f}" for v in e[2]] for e in entries], raws)
    md += ["## Table 5. F1 per class, out of fold", "",
           table(["Rank", "Model", "Macro-F1"] + [n for _, n in CLASS_CODES],
                 [[str(i + 1), e[0]] + c for i, (e, c) in enumerate(zip(entries, cells))]), ""]

    # 4. Oracle test
    rows, raws, orc = [], [], {}
    for run, name in [r for r in all_runs if "tests" in load(r[0])]:
        m = load(run)
        a, t = m["oof"]["macro_f1"], m["tests"]["oracle"]["oof"]["macro_f1"]
        orc[name] = {"as_used": a, "true_outline": t, "gain": t - a}
        rows.append([name, f"{a:.3f}", f"{t:.3f}", f"{t - a:+.3f}"])
        raws.append([round(a, 3), round(t, 3), round(t - a, 3)])
    order = sorted(range(len(rows)), key=lambda i: -raws[i][0])
    rows, raws = [rows[i] for i in order], [raws[i] for i in order]
    cells = bold_best([r[1:] for r in rows], raws)
    data["oracle"] = orc
    md += ["## Table 6. Oracle test: macro-F1 with the model's own outline and with the true outline (out of fold)", "",
           "The same trained models; at test time the predicted outline is replaced by the annotated one. The gain is "
           "how much each model's grade still depends on outline quality.", "",
           table(["Rank", "Model", "Own outline", "True outline", "Gain"],
                 [[str(i + 1), r[0]] + c for i, (r, c) in enumerate(zip(rows, cells))]), ""]

    # 5. Candidates vs MaskGeo-Net seed 2026
    rows, ps, keep = [], [], []
    for run, name in CANDIDATES:
        c = comp[f"{run} vs {PROPOSED}"]
        ps.append(c["oof"]["macro_f1"]["p"])
        keep.append((name, c))
    adj = holm(ps)
    out5 = {}
    for (name, c), p_adj in zip(keep, adj):
        o, t = c["oof"], c["test_ensemble"]
        out5[name] = {"oof_macro_f1_diff": o["macro_f1"]["diff"], "p": o["macro_f1"]["p"], "p_holm_3": p_adj,
                      "test_ensemble_macro_f1_diff": t["macro_f1"]["diff"], "test_p": t["macro_f1"]["p"]}
        rows.append([name, f"{o['macro_f1']['diff']:+.3f} ({o['macro_f1']['diff_lo']:+.3f} to "
                     f"{o['macro_f1']['diff_hi']:+.3f})", f"{o['macro_f1']['p']:.3f}", f"{p_adj:.3f}",
                     f"{o['accuracy_6class']['diff'] * 100:+.1f} points, p = {o['accuracy_6class']['p']:.2f}",
                     f"{o['dice_fractured']['mean_diff']:+.3f}, p = {o['dice_fractured']['p']:.2f}",
                     f"{t['macro_f1']['diff']:+.3f}, p = {t['macro_f1']['p']:.2f}"])
    data["vs_proposed"] = out5
    md += ["## Table 7. Each candidate minus MaskGeo-Net seed 2026 (same seed, same folds)", "",
           "Macro-F1: randomisation test (whole x-rays swapped, 95% interval of the difference); p (Holm) adjusts "
           f"across the {len(CANDIDATES)} candidates. Accuracy: exact McNemar. Dice: Wilcoxon signed-rank on fractured femurs.", "",
           table(["Candidate", "Macro-F1 difference, out of fold", "p", f"p (Holm, {len(CANDIDATES)})", "6-class accuracy",
                  "Dice (all fractures)", "Macro-F1 difference, test ensemble"], rows), ""]

    (OUT / f"{stem}.md").write_text("\n".join(md))
    (OUT / f"{stem}.json").write_text(json.dumps(data, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
