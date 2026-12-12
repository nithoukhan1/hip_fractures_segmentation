"""Loss run (Step 68, Analysis/40): error anatomy and mask-class disagreements of the two loss runs beside the filed
models, seed 2026, out of fold (the measures of scripts/loss_headroom_check.py). Also the final class loss per fold
(memorisation check). Writes results/analysis/P_loss_run/anatomy.md."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import loss_headroom_check as L  # noqa: E402

RUNS = [("MaskGeo-Net with the new loss", "A3_lossmc"), ("MaskGeo-Net as filed", "A3_geometry"),
        ("Backbone with the new loss", "S10_lossmc"), ("Backbone as filed", "S10_m0_convnext_unet")]


def last_ce(run: str) -> str:
    vals = []
    for k in range(5):
        with open(ROOT / "results" / run / "folds" / f"fold{k}" / "train_curve.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        vals.append(float(rows[-1]["ce"]))
    return f"{np.mean(vals):.4f}"


def main() -> None:
    out = ["# Loss run: where the errors are (out of fold, seed 2026)", "",
           "| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch (mean of 5 folds) |",
           "|---|---|---|---|---|---|---|---|"]
    for name, run in RUNS:
        d = L.load(run)
        p = L.decide(d, d["tau"], np.zeros(5))
        an = L.anatomy(d, p)
        y = d["y"]
        miss, fa = int(((y > 0) & (p == 0)).sum()), int(((y == 0) & (p > 0)).sum())
        out.append(f"| {name} | {L.mf1(y, p):.3f} | {an['errors']} | {an['detection']} ({miss} / {fa}) | "
                   f"{an['location']} | {an['grade_within_family']} | {an['errors_disagreeing_with_own_mask']} | "
                   f"{last_ce(run)} |")
    path = ROOT / "results" / "analysis" / "P_loss_run" / "anatomy.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
