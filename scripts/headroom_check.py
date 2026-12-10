"""How much room is left above the backbone on the released labels? (Step 58, Analysis/30)

Reads the out-of-fold decisions of every finished five-fold run (scripts/run_stats.py load_run, the threshold each run
fixed out of fold) and asks four questions:
  1. agreement: for each femur, the share of strong runs (out-of-fold macro-F1 >= .80) that classify it correctly;
  2. error types of MaskGeo-Net and the backbone (three seeds each): systematic (wrong in >= 90 % of strong runs),
     shared (wrong in 50-90 %), or model-specific (wrong in < 50 %);
  3. ceilings: the backbone's macro-F1 if every model-specific error were fixed, and if every error made by fewer than
     90 % of strong runs were fixed (an upper bound for any network trained on the same labels and images);
  4. which true classes the systematic errors fall in, and what they are called instead.
Writes results/analysis/P_headroom_check/headroom.{md,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from femurseg import metrics as M  # noqa: E402
from run_stats import load_run  # noqa: E402

CODES = ["no fracture", "Garden I-II", "Garden III-IV", "Evans I-II", "Evans III-V", "subtrochanteric"]
MASKGEO = ["A3_geometry", "A3_geometry_s3026", "A3_geometry_s4026"]
BACKBONE = ["S10_m0_convnext_unet", "S10_m0_convnext_unet_s3026", "S10_m0_convnext_unet_s4026"]


def oof(results: Path, run: str):
    try:
        _, sc = load_run(results, run)
    except Exception:
        return None
    d = sc.get("oof")
    if d is None or len(d["y"]) != 1043:
        return None
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--min-f1", type=float, default=0.80)
    a = ap.parse_args()
    res = Path(a.results)
    runs = {}
    for p in sorted(res.iterdir()):
        if p.is_dir() and (p / "per_case_oof.csv").exists():
            d = oof(res, p.name)
            if d is not None:
                runs[p.name] = d
    files = runs[MASKGEO[0]]["file"]
    order = {f: i for i, f in enumerate(files)}
    y = runs[MASKGEO[0]]["y"]
    pred = {}
    for r, d in runs.items():
        idx = np.array([order[f] for f in d["file"]])
        pr = np.empty_like(d["pred"]); pr[idx] = d["pred"]
        pred[r] = pr
    f1 = {r: M.multiclass_metrics(y, p)["macro_f1"] for r, p in pred.items()}
    strong = sorted(r for r in pred if f1[r] >= a.min_f1)
    correct = np.mean([pred[r] == y for r in strong], axis=0)

    def kind(p):
        wrong = p != y
        return {"errors": int(wrong.sum()), "systematic": int((wrong & (correct <= 0.10)).sum()),
                "shared": int((wrong & (correct > 0.10) & (correct <= 0.50)).sum()),
                "model_specific": int((wrong & (correct > 0.50)).sum())}

    def fixed_f1(p, keep_threshold):
        q = p.copy()
        fix = (q != y) & (correct > keep_threshold)
        q[fix] = y[fix]
        return M.multiclass_metrics(y, q)["macro_f1"]

    out = {"n_runs": len(pred), "n_strong": len(strong), "strong_runs": strong, "min_f1": a.min_f1,
           "femurs_wrong_in_90pct_of_strong_runs": int((correct <= 0.10).sum()),
           "femurs_right_in_all_strong_runs": int((correct == 1).sum()), "models": {}}
    for r in MASKGEO + BACKBONE:
        out["models"][r] = {"macro_f1": f1[r], **kind(pred[r]),
                            "ceiling_fix_model_specific": fixed_f1(pred[r], 0.50),
                            "ceiling_fix_all_but_systematic": fixed_f1(pred[r], 0.10)}
    sysmask = correct <= 0.10
    maj = []
    for i in np.where(sysmask)[0]:
        vals, cnt = np.unique([pred[r][i] for r in strong], return_counts=True)
        maj.append((int(y[i]), int(vals[np.argmax(cnt)])))
    pairs = {}
    for t, p in maj:
        k = f"{CODES[t]} -> {CODES[p]}"
        pairs[k] = pairs.get(k, 0) + 1
    out["systematic_pairs"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1]))
    # best possible: majority vote of strong runs, and the per-femur oracle (any strong run right)
    votes = np.array([pred[r] for r in strong])
    mv = np.array([np.bincount(votes[:, i], minlength=6).argmax() for i in range(len(y))])
    out["majority_vote_macro_f1"] = M.multiclass_metrics(y, mv)["macro_f1"]
    orc = np.where(correct > 0, y, mv)
    out["any_strong_run_right_macro_f1"] = M.multiclass_metrics(y, orc)["macro_f1"]

    dst = ROOT / "results" / "analysis" / "P_headroom_check"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "headroom.json").write_text(json.dumps(out, indent=1))
    L = ["# How much room is left above the backbone (out of fold, 1,043 femurs)", "",
         f"Strong runs (out-of-fold macro-F1 >= {a.min_f1:.2f}): {len(strong)} of {len(pred)} five-fold runs.",
         f"Femurs wrong in at least 90% of strong runs: {out['femurs_wrong_in_90pct_of_strong_runs']}; "
         f"right in every strong run: {out['femurs_right_in_all_strong_runs']}.", "",
         "| Model | Macro-F1 | Errors | Systematic (>= 90% of runs wrong) | Shared (50-90%) | Model-specific (< 50%) "
         "| Ceiling: fix model-specific | Ceiling: fix all but systematic |", "|---|---|---|---|---|---|---|---|"]
    names = {MASKGEO[0]: "MaskGeo-Net, seed 2026", MASKGEO[1]: "MaskGeo-Net, seed 3026", MASKGEO[2]: "MaskGeo-Net, seed 4026",
             BACKBONE[0]: "Backbone, seed 2026", BACKBONE[1]: "Backbone, seed 3026", BACKBONE[2]: "Backbone, seed 4026"}
    for r, m in out["models"].items():
        L.append(f"| {names[r]} | {m['macro_f1']:.3f} | {m['errors']} | {m['systematic']} | {m['shared']} | "
                 f"{m['model_specific']} | {m['ceiling_fix_model_specific']:.3f} | {m['ceiling_fix_all_but_systematic']:.3f} |")
    L += ["", f"Majority vote of the {len(strong)} strong runs: macro-F1 {out['majority_vote_macro_f1']:.3f}. "
          f"If every femur that at least one strong run gets right were right: {out['any_strong_run_right_macro_f1']:.3f}.",
          "", "## What the systematic errors are (true class -> class most runs give)", "", "| Error | Femurs |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in out["systematic_pairs"].items()]
    (dst / "headroom.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
