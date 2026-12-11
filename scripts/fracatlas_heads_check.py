"""FracAtlas: does the MaskGeo-Net head beat its own backbone on the unseen hospital? (Step 62, Analysis/34)

Seed-matched pairs (same trunk, same seed; the only difference is the class head):
  MaskGeo-Net on ConvNeXt U-Net (seeds 2026, 3026, 4026) against the ConvNeXt U-Net (same seeds), and
  MaskGeo-Net on SegFormer-B2 (seed 2026) against SegFormer-B2 with a plain class head (seed 2026).
Each model is used exactly as trained on HUSJA-UA (its 5-fold ensemble and its own out-of-fold threshold), as in
scripts/eval_fracatlas.py; nothing is fitted on FracAtlas.

For each pair, on the same 148 hips: accuracy, specificity (125 healthy hips), sensitivity (23 fractured), AUC, and
  - exact McNemar test on the right/wrong calls (all hips, and healthy hips only = specificity);
  - a paired randomisation test that swaps the two models' calls per patient group (images with file numbers within
    2 of each other, as eval_fracatlas.patient_groups), 20,000 swaps, two-sided, for the accuracy difference.
Holm across the four pairs for each test. This is a check made after the runs (not a pre-specified endpoint).

    python scripts/fracatlas_heads_check.py   -> results/analysis/P_fracatlas_heads/{heads.md,heads.json}
"""
from __future__ import annotations

import csv
import json
import random
import sys
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from eval_fracatlas import patient_groups  # noqa: E402

PAIRS = [  # (label, MaskGeo-Net run, its backbone run)
    ("ConvNeXt U-Net, seed 2026", "N_fracatlas_geometry/A3_geometry", "N_fracatlas_zero_shot/S10_m0_convnext_unet"),
    ("ConvNeXt U-Net, seed 3026", "A3_geometry_s3026/fracatlas/A3_geometry_s3026",
     "S10_m0_convnext_unet_s3026/fracatlas/S10_m0_convnext_unet_s3026"),
    ("ConvNeXt U-Net, seed 4026", "A3_geometry_s4026/fracatlas/A3_geometry_s4026",
     "S10_m0_convnext_unet_s4026/fracatlas/S10_m0_convnext_unet_s4026"),
    ("SegFormer-B2, seed 2026", "A3_segformer/fracatlas/A3_segformer",
     "S09_segformer_plainhead/fracatlas/S09_segformer_plainhead"),
]
N_SWAP = 20000


def load(rel: str) -> dict[str, dict]:
    with open(REPO / "results" / rel / "per_hip.csv", newline="") as fh:
        return {r["hip"]: r for r in csv.DictReader(fh)}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def auc(y: list[int], s: list[float]) -> float:
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main() -> int:
    rows = []
    for label, a_rel, b_rel in PAIRS:
        a, b = load(a_rel), load(b_rel)
        hips = sorted(a)
        assert set(hips) == set(b) and len(hips) == 148, (label, len(hips))
        y = [int(a[h]["y"]) for h in hips]
        ra = [int(a[h]["called"]) == y[i] for i, h in enumerate(hips)]
        rb = [int(b[h]["called"]) == y[i] for i, h in enumerate(hips)]
        neg = [i for i in range(len(hips)) if y[i] == 0]
        pos = [i for i in range(len(hips)) if y[i] == 1]
        b_all = sum(ra[i] and not rb[i] for i in range(len(hips)))
        c_all = sum(rb[i] and not ra[i] for i in range(len(hips)))
        b_neg = sum(ra[i] and not rb[i] for i in neg)
        c_neg = sum(rb[i] and not ra[i] for i in neg)
        groups = patient_groups([a[h]["image_id"] for h in hips])
        by_g: dict[str, list[int]] = {}
        for i, h in enumerate(hips):
            by_g.setdefault(groups[a[h]["image_id"]], []).append(i)
        d_obs = (sum(ra) - sum(rb)) / len(hips)
        rng = random.Random(2026)
        diffs = [sum(int(ra[i]) - int(rb[i]) for i in idx) for idx in by_g.values()]
        hits = 0
        for _ in range(N_SWAP):
            d = sum(v if rng.random() < 0.5 else -v for v in diffs) / len(hips)
            hits += abs(d) >= abs(d_obs) - 1e-12
        rows.append({
            "pair": label, "maskgeo": a_rel.split("/")[-1], "backbone": b_rel.split("/")[-1],
            "acc_maskgeo": sum(ra) / len(hips), "acc_backbone": sum(rb) / len(hips),
            "spec_maskgeo": sum(ra[i] for i in neg) / len(neg), "spec_backbone": sum(rb[i] for i in neg) / len(neg),
            "sens_maskgeo": sum(ra[i] for i in pos) / len(pos), "sens_backbone": sum(rb[i] for i in pos) / len(pos),
            "auc_maskgeo": auc(y, [float(a[h]["score"]) for h in hips]),
            "auc_backbone": auc(y, [float(b[h]["score"]) for h in hips]),
            "only_maskgeo_right": b_all, "only_backbone_right": c_all,
            "p_mcnemar_all": mcnemar_exact(b_all, c_all),
            "healthy_only_maskgeo_right": b_neg, "healthy_only_backbone_right": c_neg,
            "p_mcnemar_healthy": mcnemar_exact(b_neg, c_neg),
            "p_patient_swap": (hits + 1) / (N_SWAP + 1), "n_patient_groups": len(by_g),
            "thr_maskgeo": float(a[hips[0]]["threshold"]), "thr_backbone": float(b[hips[0]]["threshold"]),
        })
    for key in ("p_mcnemar_all", "p_mcnemar_healthy", "p_patient_swap"):
        for r, p in zip(rows, holm([r[key] for r in rows])):
            r[key + "_holm"] = p
    out = REPO / "results" / "analysis" / "P_fracatlas_heads"
    out.mkdir(parents=True, exist_ok=True)
    (out / "heads.json").write_text(json.dumps(rows, indent=2) + "\n")
    md = ["# FracAtlas: MaskGeo-Net head against its own backbone, seed-matched (Analysis/34)", "",
          "148 hips (23 fractured, 125 healthy); each model as trained on HUSJA-UA, its own out-of-fold threshold. "
          "Holm across the four pairs. A check made after the runs.", "",
          "| Trunk and seed | Accuracy, MaskGeo-Net / backbone | Specificity | Sensitivity | AUC | Only MaskGeo-Net right / only backbone right | McNemar p (Holm) | Healthy hips: McNemar p (Holm) | Patient-swap p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['pair']} | **{r['acc_maskgeo']:.3f}** / {r['acc_backbone']:.3f} | "
                  f"{r['spec_maskgeo']:.3f} / {r['spec_backbone']:.3f} | {r['sens_maskgeo']:.3f} / {r['sens_backbone']:.3f} | "
                  f"{r['auc_maskgeo']:.3f} / {r['auc_backbone']:.3f} | {r['only_maskgeo_right']} / {r['only_backbone_right']} | "
                  f"{r['p_mcnemar_all']:.2g} ({r['p_mcnemar_all_holm']:.2g}) | {r['p_mcnemar_healthy']:.2g} "
                  f"({r['p_mcnemar_healthy_holm']:.2g}) | {r['p_patient_swap']:.2g} ({r['p_patient_swap_holm']:.2g}) |")
    (out / "heads.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
