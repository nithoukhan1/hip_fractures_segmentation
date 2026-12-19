"""Pre-check of a "completely new idea" (Step 70, Analysis/42 section 4): could a model that abstains on its least
certain femurs (selective prediction, deferral to a radiologist) give MaskGeo-Net a clear win? Measured on the saved
out-of-fold predictions, seed 2026, without new training.

For MaskGeo-Net and the backbone (ConvNeXt U-Net) it ranks the 1,043 femurs by several confidence scores and reports
the area under the risk-coverage curve (AURC, lower is better; risk = 6-class error) and macro-F1 on the most certain
90% and 80% of femurs. Scores: highest class probability, margin of the two highest, negative entropy, agreement of the
three seeds plus highest probability, mean probability of the three seeds (a deep ensemble), and a learned error
predictor (gradient boosting on those signals and the predicted mask area, cross-fitted by fold). "Best possible" ranks
every error last. Also counts how many of the 62 hardest femurs fall in the least certain 20%.
Writes results/analysis/P_selective_check/selective.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import loss_headroom_check as L  # noqa: E402
from new_encoder_check import hardest_femurs  # noqa: E402

MODELS = [("MaskGeo-Net", "A3_geometry", ["A3_geometry_s3026", "A3_geometry_s4026"]),
          ("Backbone ConvNeXt U-Net", "S10_m0_convnext_unet", ["S10_m0_convnext_unet_s3026", "S10_m0_convnext_unet_s4026"])]


def aurc(conf: np.ndarray, err: np.ndarray) -> float:
    e = err[np.argsort(-conf, kind="stable")]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def f1_at(conf, y, p, cov: float) -> float:
    i = np.argsort(-conf, kind="stable")[: int(round(cov * len(y)))]
    return L.mf1(y[i], p[i])


def main() -> None:
    from sklearn.ensemble import GradientBoostingClassifier

    hard, _ = hardest_femurs()
    out = ["# Selective prediction pre-check (out of fold, seed 2026)", "",
           "AURC = area under the risk-coverage curve (lower is better). Macro-F1 on the most certain 90% and 80% of the "
           "1,043 femurs. Hardest femurs = how many of the 62 hardest femurs are among the least certain 20%.", "",
           "| Model | Confidence score | AURC | Macro-F1, 90% kept | Macro-F1, 80% kept | Hardest femurs in the least certain 20% |",
           "|---|---|---|---|---|---|"]
    for name, run, seeds in MODELS:
        d = L.load(run)
        p = L.decide(d, d["tau"], np.zeros(5))
        y = d["y"]
        err = (p != y).astype(float)
        probs = np.column_stack([1 - d["score"], d["conf"]])
        srt = np.sort(probs, 1)
        msp, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
        ent = -(probs * np.log(np.clip(probs, 1e-9, 1))).sum(1)
        agree, mean_p = np.zeros(len(y)), probs.copy()
        for s in seeds:
            ds = L.load(s)
            assert (ds["file"] == d["file"]).all()
            agree += L.decide(ds, ds["tau"], np.zeros(5)) == p
            mean_p += np.column_stack([1 - ds["score"], ds["conf"]])
        mean_p /= 1 + len(seeds)
        X = np.column_stack([msp, margin, ent, np.log1p(np.nan_to_num(d["area"], nan=0.0)), probs, agree])
        learned = np.zeros(len(y))
        for k in range(5):
            tr = d["fold"] != k
            m = GradientBoostingClassifier(random_state=0, max_depth=2, n_estimators=150).fit(X[tr], err[tr])
            learned[~tr] = -m.predict_proba(X[~tr])[:, 1]
        is_hard = np.array([f in hard for f in d["file"]])
        scores = [("Highest class probability", msp), ("Margin of the two highest", margin), ("Negative entropy", -ent),
                  ("Seed agreement + highest probability", agree + msp), ("Three-seed mean probability (deep ensemble)",
                                                                           mean_p.max(1)),
                  ("Learned error predictor (cross-fitted)", learned), ("Best possible (every error last)", -err)]
        for sname, c in scores:
            low = np.argsort(c, kind="stable")[: int(round(0.2 * len(y)))]
            out.append(f"| {name} | {sname} | {aurc(c, err):.4f} | {f1_at(c, y, p, .9):.3f} | {f1_at(c, y, p, .8):.3f} | "
                       f"{int(is_hard[low].sum())} of {int(is_hard.sum())} |")
    path = ROOT / "results" / "analysis" / "P_selective_check" / "selective.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
