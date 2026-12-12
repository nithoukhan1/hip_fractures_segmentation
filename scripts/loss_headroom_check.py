"""Could a different loss function lift MaskGeo-Net above its backbone? (Step 66, Analysis/38). No training.

Reads only the filed out-of-fold predictions of MaskGeo-Net and the ConvNeXt U-Net backbone (three seeds each) and
asks what the loss families that act on the DECISION could reach, at most, on the released labels:

  1. Class re-balancing (class-balanced, focal-as-reweighting, LDAM, logit adjustment). In the long-tail literature
     these losses mainly move the class boundaries; post-hoc logit adjustment matches them closely (Menon et al.,
     ICLR 2021). So we give each model the best per-class offsets on its own log-probabilities, fitted honestly by
     nested cross-validation (fitted on four folds, applied to the fifth), plus the fracture threshold. This is an
     optimistic stand-in for "re-train with a re-balancing loss": the offsets are tuned for macro-F1 itself.
     a) Menon logit adjustment with tau = 1 (no fitting at all: subtract the log class prior);
     b) nested-CV offsets for the five fracture classes and the threshold, chosen to maximise macro-F1.
  2. Error anatomy: for each model, how many errors are detection, location or grade errors; how many grade errors are
     between the two grades of one family (the only place an ordinal loss could act), and how many errors disagree
     with the model's own mask (fracture called with an empty mask, or no fracture called with a mask): the most that
     a mask-class consistency loss could act on.
  3. Paired tests: adjusted MaskGeo-Net against the plain and the adjusted backbone of the same seed (randomisation
     test per x-ray, as scripts/run_stats.py).

Writes results/analysis/P_loss_headroom/{loss_headroom.md,loss_headroom.json}.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from femurseg import metrics as M  # noqa: E402
from femurseg import stats as S  # noqa: E402
from femurseg.data import DEFAULT_FOLDS_CSV, load_records  # noqa: E402

CODES = ["no fracture", "Garden I-II", "Garden III-IV", "Evans I-II", "Evans III-V", "subtrochanteric"]
FAMILY = {0: "none", 1: "neck", 2: "neck", 3: "pertrochanteric", 4: "pertrochanteric", 5: "subtrochanteric"}
PAIRS = [("A3_geometry", "S10_m0_convnext_unet", "2026"), ("A3_geometry_s3026", "S10_m0_convnext_unet_s3026", "3026"),
         ("A3_geometry_s4026", "S10_m0_convnext_unet_s4026", "4026")]
GRID = np.round(np.arange(-3.0, 3.01, 0.25), 2)


def load(run: str) -> dict:
    d = ROOT / "results" / run
    tau = json.loads((d / "metrics.json").read_text())["thresholds"]["oof_youden"]
    with open(d / "per_case_oof.csv", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["file"])
    num = lambda v: float(v) if v not in ("", None) else float("nan")  # noqa: E731
    return {"file": np.array([r["file"] for r in rows]), "fold": np.array([int(float(r["fold"])) for r in rows]),
            "y": np.array([int(r["cls6_true"]) for r in rows]), "score": np.array([num(r["score"]) for r in rows]),
            "conf": np.array([[num(r[f"conf_{c}"]) for c in range(1, 6)] for r in rows]),
            "area": np.array([num(r["area_top"]) for r in rows]), "tau": float(tau)}


def decide(d: dict, tau: float, bias: np.ndarray) -> np.ndarray:
    """The rule of every network run: fracture if score >= tau, then the most likely fracture class (+ offsets)."""
    logc = np.log(np.clip(d["conf"], 1e-9, None)) + bias
    return np.where(d["score"] >= tau, 1 + logc.argmax(1), 0)


def mf1(y, p) -> float:
    return M.multiclass_metrics(y, p)["macro_f1"]


def fit_offsets(d: dict, idx: np.ndarray) -> tuple[float, np.ndarray]:
    """Coordinate ascent of macro-F1 on the femurs idx: 5 class offsets (grid -3..3) and the threshold."""
    sub = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    taus = np.unique(np.quantile(sub["score"], np.linspace(0.2, 0.5, 31)).tolist() + [d["tau"]])
    tau, bias = d["tau"], np.zeros(5)
    best = mf1(sub["y"], decide(sub, tau, bias))
    for _ in range(4):
        improved = False
        for c in range(5):
            for g in GRID:
                b = bias.copy(); b[c] = g
                v = mf1(sub["y"], decide(sub, tau, b))
                if v > best + 1e-9:
                    best, bias, improved = v, b, True
        for t in taus:
            v = mf1(sub["y"], decide(sub, t, bias))
            if v > best + 1e-9:
                best, tau, improved = v, t, True
        if not improved:
            break
    return tau, bias


def nested(d: dict) -> np.ndarray:
    pred = np.zeros_like(d["y"])
    for k in range(5):
        tr, te = d["fold"] != k, d["fold"] == k
        tau, bias = fit_offsets(d, np.where(tr)[0])
        sub = {kk: (v[te] if isinstance(v, np.ndarray) else v) for kk, v in d.items()}
        pred[te] = decide(sub, tau, bias)
    return pred


def menon(d: dict) -> np.ndarray:
    """Logit adjustment, tau = 1, priors of the fracture classes from the training labels (no fitting)."""
    prior = np.array([np.mean(d["y"] == c) for c in range(1, 6)])
    return decide(d, d["tau"], -np.log(prior / prior.sum()))


def anatomy(d: dict, pred: np.ndarray) -> dict:
    y, wrong = d["y"], pred != d["y"]
    det = wrong & ((y > 0) != (pred > 0))
    fam = np.array([FAMILY[int(a)] for a in y]); famp = np.array([FAMILY[int(a)] for a in pred])
    loc = wrong & ~det & (fam != famp)
    grade = wrong & ~det & (fam == famp)
    has_mask = np.nan_to_num(d["area"]) > 0
    mask_disagree = wrong & (((pred > 0) & ~has_mask) | ((pred == 0) & has_mask))
    fixed = pred.copy(); fixed[mask_disagree] = y[mask_disagree]
    return {"macro_f1_if_mask_disagreements_fixed": mf1(y, fixed), "errors": int(wrong.sum()), "detection": int(det.sum()), "location": int(loc.sum()),
            "grade_within_family": int(grade.sum()),
            "grade_neck": int((grade & (fam == "neck")).sum()),
            "grade_pertrochanteric": int((grade & (fam == "pertrochanteric")).sum()),
            "errors_disagreeing_with_own_mask": int(mask_disagree.sum()),
            "all_femurs_disagreeing_with_own_mask": int((((pred > 0) & ~has_mask) | ((pred == 0) & has_mask)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    a = ap.parse_args()
    group_of = {(r.split, r.file): r.group for r in load_records(DEFAULT_FOLDS_CSV)}
    out = {"seeds": {}}
    for mg, bb, seed in PAIRS:
        dm, db = load(mg), load(bb)
        assert (dm["file"] == db["file"]).all()
        groups = np.array([group_of[("train", f)] for f in dm["file"]])
        y = dm["y"]
        res = {}
        preds = {}
        for name, d in (("MaskGeo-Net", dm), ("Backbone", db)):
            plain = decide(d, d["tau"], np.zeros(5))
            lam = menon(d)
            nst = nested(d)
            preds[name] = {"plain": plain, "nested": nst}
            res[name] = {"run": mg if d is dm else bb, "plain": mf1(y, plain), "logit_adjusted_tau1": mf1(y, lam),
                         "nested_offsets": mf1(y, nst),
                         "garden12_recall_plain": float(np.mean(plain[y == 1] == 1)),
                         "garden12_recall_nested": float(np.mean(nst[y == 1] == 1)),
                         "accuracy_plain": float(np.mean(plain == y)), "accuracy_nested": float(np.mean(nst == y)),
                         "anatomy": anatomy(d, plain)}
        f = lambda yy, pp: mf1(yy, pp)  # noqa: E731
        t1 = S.permutation_test(f, y, preds["MaskGeo-Net"]["nested"], preds["Backbone"]["plain"],
                                n_perm=a.n_perm, groups=groups)
        t2 = S.permutation_test(f, y, preds["MaskGeo-Net"]["nested"], preds["Backbone"]["nested"],
                                n_perm=a.n_perm, groups=groups)
        res["tests"] = {"maskgeo_adjusted_vs_backbone_plain": {"diff": t1["diff"], "p": t1["p"]},
                        "maskgeo_adjusted_vs_backbone_adjusted": {"diff": t2["diff"], "p": t2["p"]}}
        out["seeds"][seed] = res

    L = ["# Could a loss that moves the class boundaries lift MaskGeo-Net above its backbone? (no training)", "",
         "Out of fold, 1,043 femurs, the filed predictions of three seeds of each model. 'Offsets fitted by nested "
         "cross-validation' = the best per-class shifts of the log-probabilities and the best fracture threshold for "
         "macro-F1, fitted on four folds and applied to the fifth: an optimistic stand-in for retraining with a "
         "class-balanced, focal, LDAM or logit-adjusted loss. 'Logit adjustment' = Menon et al. with tau 1, no fitting.",
         "", "## Macro-F1", "",
         "| Seed | Model | As trained | Logit adjustment | Offsets fitted by nested cross-validation | Garden I-II recall: as trained / fitted | Accuracy: as trained / fitted |",
         "|---|---|---|---|---|---|---|"]
    for seed, r in out["seeds"].items():
        for name in ("MaskGeo-Net", "Backbone"):
            v = r[name]
            L.append(f"| {seed} | {name} | {v['plain']:.3f} | {v['logit_adjusted_tau1']:.3f} | {v['nested_offsets']:.3f} | "
                     f"{v['garden12_recall_plain']:.3f} / {v['garden12_recall_nested']:.3f} | "
                     f"{100*v['accuracy_plain']:.1f}% / {100*v['accuracy_nested']:.1f}% |")
    L += ["", "## Paired tests (randomisation per x-ray)", "",
          "| Seed | MaskGeo-Net with fitted offsets against the backbone as trained | against the backbone with fitted offsets |",
          "|---|---|---|"]
    for seed, r in out["seeds"].items():
        t = r["tests"]
        a1, a2 = t["maskgeo_adjusted_vs_backbone_plain"], t["maskgeo_adjusted_vs_backbone_adjusted"]
        L.append(f"| {seed} | {a1['diff']:+.3f} (p {a1['p']:.3f}) | {a2['diff']:+.3f} (p {a2['p']:.3f}) |")
    L += ["", "## Where the errors are (models as trained)", "",
          "| Seed | Model | Errors | Fracture against no fracture | Wrong location | Wrong grade, right family (neck / pertrochanteric) | Errors that disagree with the model's own mask | Macro-F1 if all of those were fixed |",
          "|---|---|---|---|---|---|---|---|"]
    for seed, r in out["seeds"].items():
        for name in ("MaskGeo-Net", "Backbone"):
            an = r[name]["anatomy"]
            L.append(f"| {seed} | {name} | {an['errors']} | {an['detection']} | {an['location']} | "
                     f"{an['grade_within_family']} ({an['grade_neck']} / {an['grade_pertrochanteric']}) | "
                     f"{an['errors_disagreeing_with_own_mask']} | {an['macro_f1_if_mask_disagreements_fixed']:.3f} |")
    d = ROOT / "results" / "analysis" / "P_loss_headroom"
    d.mkdir(parents=True, exist_ok=True)
    (d / "loss_headroom.json").write_text(json.dumps(out, indent=2, default=float))
    (d / "loss_headroom.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
