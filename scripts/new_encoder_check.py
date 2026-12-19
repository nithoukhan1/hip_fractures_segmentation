"""New encoders (Step 70, Analysis/42): error anatomy and mask-class disagreements of MaskGeo-Net on Swin-Base and on
MambaVision-Tiny beside the filed models, seed 2026, out of fold (the measures of scripts/loss_headroom_check.py), with
the final class loss per fold (memorisation check), the runtime and the peak GPU memory. Also: how many of the 62
"hardest femurs" each model gets right (the femurs wrong in at least 90% of the 38 strong runs of Analysis/30, recomputed
from exactly those 38 runs, so the two new runs do not change the list).
Writes results/analysis/P_new_encoders/anatomy.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import loss_headroom_check as L  # noqa: E402
from headroom_check import oof  # noqa: E402
from loss_run_check import last_ce  # noqa: E402

RUNS = [("MaskGeo-Net on Swin-Base", "A3_swinb"), ("MaskGeo-Net on MambaVision-Tiny", "A3_mambavision"),
        ("MaskGeo-Net on ConvNeXt-Tiny (as filed)", "A3_geometry"), ("Backbone ConvNeXt U-Net (as filed)", "S10_m0_convnext_unet")]


def gpu_and_minutes(run: str) -> str:
    mins, mem = [], []
    for k in range(5):
        meta = json.loads((ROOT / "results" / run / "folds" / f"fold{k}" / "fold_meta.json").read_text())
        mins.append(meta.get("train_minutes") or 0)
        if meta.get("peak_gpu_memory_gb") is not None:
            mem.append(meta["peak_gpu_memory_gb"])
    m = f"{max(mem):.1f}" if mem else "n/a"
    return f"{np.mean(mins):.0f} | {m}"


def hardest_femurs():
    """The femurs wrong in >= 90% of the 38 strong runs listed in results/analysis/P_headroom_check/headroom.json."""
    hc = json.loads((ROOT / "results" / "analysis" / "P_headroom_check" / "headroom.json").read_text())
    runs = [oof(ROOT / "results", r) for r in hc["strong_runs"]]
    files = runs[0]["file"]
    y = dict(zip(files, runs[0]["y"]))
    right = {f: 0 for f in files}
    for d in runs:
        for f, yy, pp in zip(d["file"], d["y"], d["pred"]):
            right[f] += int(yy == pp)
    hard = {f for f, c in right.items() if c / len(runs) <= 0.10}
    assert len(hard) == hc["femurs_wrong_in_90pct_of_strong_runs"], (len(hard), hc["femurs_wrong_in_90pct_of_strong_runs"])
    return hard, y


def hard_right(run: str, hard: set, y: dict) -> int:
    d = oof(ROOT / "results", run)
    return sum(int(p == y[f]) for f, p in zip(d["file"], d["pred"]) if f in hard)


def main() -> None:
    hard, ytrue = hardest_femurs()
    out = ["# New encoders: where the errors are (out of fold, seed 2026)", "",
           "| Model | Macro-F1 | Errors | Fracture against no fracture (missed / false alarms) | Wrong location | "
           "Wrong grade, right family | Errors that disagree with the model's own mask | Class loss in the last epoch "
           "(mean of 5 folds) | Hardest femurs right (of %d) | Training minutes per fold | Peak GPU memory (GB) |" % len(hard),
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, run in RUNS:
        d = L.load(run)
        p = L.decide(d, d["tau"], np.zeros(5))
        an = L.anatomy(d, p)
        y = d["y"]
        miss, fa = int(((y > 0) & (p == 0)).sum()), int(((y == 0) & (p > 0)).sum())
        out.append(f"| {name} | {L.mf1(y, p):.3f} | {an['errors']} | {an['detection']} ({miss} / {fa}) | "
                   f"{an['location']} | {an['grade_within_family']} | {an['errors_disagreeing_with_own_mask']} | "
                   f"{last_ce(run)} | {hard_right(run, hard, ytrue)} | {gpu_and_minutes(run)} |")
    path = ROOT / "results" / "analysis" / "P_new_encoders" / "anatomy.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
