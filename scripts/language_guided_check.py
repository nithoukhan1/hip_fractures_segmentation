"""Language-guided run (Step 72, Analysis/44): error anatomy of MaskGeo-Net with the class-definition text head and of
the plain MedSigLIP classifier beside MaskGeo-Net and the backbone as filed, seed 2026, out of fold (the measures of
scripts/loss_headroom_check.py), with the final class loss per fold (memorisation check), how many of the 62 hardest
femurs each model gets right (scripts/new_encoder_check.hardest_femurs), the training minutes and peak GPU memory.
Also: the femurs the text head fixes and breaks against MaskGeo-Net as filed, per error type.
Writes results/analysis/P_language_guided/anatomy.md."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import loss_headroom_check as L  # noqa: E402
from loss_run_check import last_ce  # noqa: E402
from new_encoder_check import gpu_and_minutes, hard_right, hardest_femurs  # noqa: E402

RUNS = [("MaskGeo-Net with the text head", "A3_text"), ("MaskGeo-Net (as filed)", "A3_geometry"),
        ("Backbone ConvNeXt U-Net (as filed)", "S10_m0_convnext_unet"), ("Plain MedSigLIP classifier", "S12_medsiglip")]
NO_MASK = {"S12_medsiglip"}


def main() -> None:
    hard, ytrue = hardest_femurs()
    out = ["# Language-guided run: where the errors are (out of fold, seed 2026)", "",
           "| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | "
           "Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch "
           "(mean of 5 folds) | Hardest femurs right (of %d) | Training minutes per fold | Peak GPU memory (GB) |" % len(hard),
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    preds = {}
    for name, run in RUNS:
        d = L.load(run)
        p = L.decide(d, d["tau"], np.zeros(5))
        preds[run] = (d, p)
        an = L.anatomy(d, p)
        y = d["y"]
        miss, fa = int(((y > 0) & (p == 0)).sum()), int(((y == 0) & (p > 0)).sum())
        dis = "n/a (no mask)" if run in NO_MASK else an["errors_disagreeing_with_own_mask"]
        out.append(f"| {name} | {L.mf1(y, p):.3f} | {an['errors']} | {an['detection']} ({miss} / {fa}) | "
                   f"{an['location']} | {an['grade_within_family']} | {dis} | "
                   f"{last_ce(run)} | {hard_right(run, hard, ytrue)} | {gpu_and_minutes(run)} |")
    (dt, pt), (dg, pg) = preds["A3_text"], preds["A3_geometry"]
    assert (dt["file"] == dg["file"]).all()
    y = dt["y"]
    fixed, broken = (pt == y) & (pg != y), (pt != y) & (pg == y)
    out += ["", "## The text head against MaskGeo-Net as filed (same femurs)", "",
            f"- Femurs the text head gets right and MaskGeo-Net wrong: **{int(fixed.sum())}**",
            f"- Femurs the text head gets wrong and MaskGeo-Net right: **{int(broken.sum())}**", "",
            "| True class | Femurs | Fixed | Broken |", "|---|---|---|---|"]
    names = ["No fracture", "Garden I-II", "Garden III-IV", "Evans I-II", "Evans III-V", "Subtrochanteric"]
    for c, n in enumerate(names):
        m = y == c
        out.append(f"| {n} | {int(m.sum())} | {int((fixed & m).sum())} | {int((broken & m).sum())} |")
    path = ROOT / "results" / "analysis" / "P_language_guided" / "anatomy.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
