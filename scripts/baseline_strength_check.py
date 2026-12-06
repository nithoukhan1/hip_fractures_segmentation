"""Baseline-strength check (Analysis/18 sections 1-3): why the ConvNeXt U-Net does well on HUSJA-UA, where its
errors sit, and which weak spots of the dataset no filed run has used. Reads only filed files: the per-femur
out-of-fold predictions of the runs, their out-of-fold thresholds, their training curves, the folds table and the
EDA per-image table (mask geometry and image statistics of the released references).

Decision rule as everywhere: fracture if score >= the run's out-of-fold Youden threshold, class = top class.

Sections of the report:
  1. what the ConvNeXt U-Net separates well: fracture vs none, location, grade within location (AUC of its own
     probabilities), against the released mask geometry (what the outline alone tells);
  2. how its training goes: the class loss reaches zero early, so the grade labels are memorised;
  3. where macro-F1 is lost: per-class F1, how far each class is from the target, decision-rule ceilings
     (per-class bias fitted out of fold on the other four parts, and fitted on all, which is optimistic);
  4. are its errors systematic (most of the 28 runs make them too) or chance;
  5. errors by image and mask factors (contrast, black border, sharpness, mask size, side, two-femur x-rays);
  6. grade errors against the outline: do the misgraded femurs have the outline of the other grade?

    python scripts/baseline_strength_check.py > results/analysis/baseline_strength/report.txt
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv
import json
from collections import Counter

import numpy as np
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

R = "results/"
BEST, TWIN = "S10_m0_convnext_unet", "A1_m0_deletion"
RUNS = ["S01_yolov8s_seg_1024", "S02_yolov8s_seg_640", "S03_yolo11s_seg_1024", "S04_densenet121", "S05_efficientnet_b4",
        "S06_convnext_tiny", "S07_unet_r34", "S08_deeplabv3p_r34", "S09_segformer_b2", "S10_m0_convnext_unet",
        "A1_m0_deletion", "A2_region", "A3_geometry", "A4_hierarchy", "A5_shared_grade", "A6_slgnet", "R1_aasn",
        "R2_random_ref", "R3_nearest_ref", "R4_refrac", "R5_concat", "R6a_no_align", "R6b_affine", "R7_partner",
        "N1_segzoom", "N2_bgc_full", "N2_bgc_train", "N3_fracyolo_predict"]
CLASS = ["no fracture", "neck Garden I-II", "neck Garden III-IV", "pertrochanteric Evans I-II",
         "pertrochanteric Evans III-V", "subtrochanteric"]
LOC = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}


def rows(run, part="oof"):
    return {r["file"]: r for r in csv.DictReader(open(f"{R}{run}/per_case_{part}.csv"))}


def tau(run):
    return json.load(open(f"{R}{run}/metrics.json"))["thresholds"]["oof_youden"]


base = rows(BEST)
FILES = sorted(base)
Y = np.array([int(base[f]["cls6_true"]) for f in FILES])
FOLD = np.array([int(base[f]["fold"]) for f in FILES])
folds = {r["file"]: r for r in csv.DictReader(open("splits/folds_v1.csv"))}
eda = {r["file"]: r for r in csv.DictReader(open("EDA/per_image_stats.csv")) if r["split"] in ("train", "val")}
XRAY = np.array([folds[f]["xray_id"] for f in FILES])


def probs(run):
    r = rows(run)
    p = np.array([[float(r[f][f"conf_{k}"] or 0) for k in range(1, 6)] for f in FILES])
    s = np.array([float(r[f]["score"]) for f in FILES])
    return np.column_stack([1 - s, p]), s


def decide(run):
    r = rows(run)
    t = tau(run)
    return np.array([int(float(r[f]["top_cls6"] or 0)) if float(r[f]["score"]) >= t else 0 for f in FILES])


def macro(y, p):
    return f1_score(y, p, labels=range(6), average="macro", zero_division=0)


def decide_bias(P, s, t, b):
    """Fracture if score >= t; class = argmax of log p_c + b_c over the five fracture classes."""
    top = np.argmax(np.log(np.clip(P[:, 1:], 1e-12, 1)) + b[None, :], axis=1) + 1
    return np.where(s >= t, top, 0)


def fit_bias(P, s, t, y, grid=np.linspace(-3, 3, 25), sweeps=3):
    b = np.zeros(5)
    for _ in range(sweeps):
        for c in range(5):
            best = (macro(y, decide_bias(P, s, t, b)), b[c])
            for g in grid:
                bb = b.copy()
                bb[c] = g
                m = macro(y, decide_bias(P, s, t, bb))
                if m > best[0] + 1e-9:
                    best = (m, g)
            b[c] = best[1]
    return b


def fl(v):
    return float(v) if v not in ("", None) else float("nan")


def auc(y, x):
    return roc_auc_score(y, x) if len(set(y)) == 2 else float("nan")


P, S = probs(BEST)
D = decide(BEST)
T = tau(BEST)
print("BASELINE-STRENGTH CHECK, out of fold (1,043 femurs, 701 x-rays); ConvNeXt U-Net =", BEST)
print(f"macro-F1 {macro(Y, D):.3f}, correct {int((D == Y).sum())}, threshold {T:.4f}\n")

# 1 ----------------------------------------------------------------------------------------------------------------
print("1. What the ConvNeXt U-Net separates well (AUC of its own out-of-fold probabilities)")
fx = Y > 0
print(f"   fracture vs none (all 1,043): AUC {auc(fx.astype(int), S):.3f}")
loc_true = np.array([LOC[c] for c in Y])
for name, (a, b) in {"neck vs pertrochanteric": (1, 2), "pertrochanteric vs subtrochanteric": (2, 3)}.items():
    m = np.isin(loc_true, [a, b])
    pa = P[:, [c for c in range(1, 6) if LOC[c] == a]].sum(1)
    pb = P[:, [c for c in range(1, 6) if LOC[c] == b]].sum(1)
    print(f"   {name} (true fractures there, n={m.sum()}): AUC {auc((loc_true[m] == b).astype(int), (pb / (pa + pb + 1e-12))[m]):.3f}")
geo = {f: eda[f] for f in FILES}
bh = np.array([fl(geo[f]["mask_bh"]) for f in FILES])
area = np.array([fl(geo[f]["mask_area_frac"]) for f in FILES])
cy = np.array([fl(geo[f]["mask_cy"]) for f in FILES])
cx = np.array([fl(geo[f]["mask_cx"]) for f in FILES])
pred_area = np.array([float(base[f]["area_top"] or 0) for f in FILES])
for name, lo, hi in [("Garden I-II vs III-IV", 1, 2), ("Evans I-II vs III-V", 3, 4)]:
    m = np.isin(Y, [lo, hi])
    yy = (Y[m] == hi).astype(int)
    net = (P[:, hi] / (P[:, lo] + P[:, hi] + 1e-12))[m]
    print(f"   {name} (n={m.sum()}: {int((yy == 0).sum())} low, {int(yy.sum())} high)")
    print(f"      network grade probability AUC {auc(yy, net):.3f};  released outline height AUC {auc(yy, bh[m]):.3f}, "
          f"area AUC {auc(yy, area[m]):.3f};  network's own mask area AUC {auc(yy, pred_area[m]):.3f}")
    print(f"      grade right when location right: {np.mean(((D[m] == Y[m])[np.isin(D[m], [lo, hi])])):.3f} "
          f"(of {int(np.isin(D[m], [lo, hi]).sum())})")
print()

# 2 ----------------------------------------------------------------------------------------------------------------
print("2. How its training goes (fold means of the training curve; class loss = cross-entropy on training femurs)")
curves = []
for k in range(5):
    cr = list(csv.DictReader(open(f"{R}{BEST}/folds/fold{k}/train_curve.csv")))
    curves.append({int(r["epoch"]): r for r in cr})
for e in (1, 5, 10, 15, 20, 30, 45, 60):
    ce = np.mean([float(c[e]["ce"]) for c in curves if e in c])
    dl = np.mean([float(c[e]["seg_dice"]) for c in curves if e in c])
    print(f"   epoch {e:2d}: class loss {ce:.4f}   mask Dice loss {dl:.4f}")
first = [min(e for e, r in c.items() if float(r["ce"]) < 0.01) for c in curves]
print(f"   first epoch with class loss < 0.01, per fold: {first}  -> the training grades are memorised by then; the")
print("   remaining epochs refine the mask only (class loss is already about zero, so it gives no more signal)\n")

# 3 ----------------------------------------------------------------------------------------------------------------
print("3. Where macro-F1 is lost")
f1c = f1_score(Y, D, labels=range(6), average=None, zero_division=0)
n = Counter(Y.tolist())
for c in range(6):
    rec = np.mean(D[Y == c] == c)
    prec = np.mean(Y[D == c] == c) if (D == c).any() else float("nan")
    print(f"   {CLASS[c]:30s} n={n[c]:4d} ({n[c] / len(Y):5.1%})  recall {rec:.3f}  precision {prec:.3f}  F1 {f1c[c]:.3f}"
          f"  -> macro-F1 if this class alone reached F1 .90: {macro(Y, D) + (0.9 - f1c[c]) / 6:.3f}")
print(f"   target .845 = +{.845 - macro(Y, D):.3f} macro-F1 = +{6 * (.845 - macro(Y, D)):.3f} summed class F1")
bias_all = fit_bias(P, S, T, Y)
cross = np.zeros_like(D)
biases = []
for k in range(5):
    tr, te = FOLD != k, FOLD == k
    b = fit_bias(P[tr], S[tr], T, Y[tr])
    biases.append(b)
    cross[te] = decide_bias(P[te], S[te], T, b)
print(f"   per-class bias on the top-class choice (fracture threshold unchanged):")
print(f"      fitted on the other four parts, applied to the fifth: macro-F1 {macro(Y, cross):.3f} "
      f"(per-class F1 {' '.join(f'{v:.2f}' for v in f1_score(Y, cross, labels=range(6), average=None))})")
print(f"      fitted on all 1,043 (optimistic ceiling of any re-weighting): macro-F1 {macro(Y, decide_bias(P, S, T, bias_all)):.3f}"
      f"  biases {' '.join(f'{v:+.2f}' for v in bias_all)}")
print()

# 4 ----------------------------------------------------------------------------------------------------------------
print("4. Are the errors systematic? For each ConvNeXt U-Net error: how many of the 28 runs also get that femur wrong")
wrong = np.zeros(len(FILES), int)
same = np.zeros(len(FILES), int)
for run in RUNS:
    d = decide(run)
    wrong += d != Y
    same += d == D
err = D != Y
bins = [(0, 13, "at most 13 of 28 (chance errors)"), (14, 21, "14-21 of 28"), (22, 28, "22-28 of 28 (systematic)")]
for lo, hi, name in bins:
    m = err & (wrong >= lo) & (wrong <= hi)
    print(f"   {name:35s} {int(m.sum()):3d} errors; of these, most runs give the same wrong answer: "
          f"{int((m & (same >= 22)).sum())}")
twin = decide(TWIN)
print(f"   the second ConvNeXt U-Net training ({TWIN}) repeats {int((err & (twin == D)).sum())} of the {int(err.sum())} errors "
      f"exactly, and gets {int((err & (twin == Y)).sum())} of them right; it errs on {int(((twin != Y) & ~err).sum())} femurs the first gets right")
print()

# 5 ----------------------------------------------------------------------------------------------------------------
print("5. Error rate by image and mask factors (fractured femurs only unless said; tertiles; chi-square p)")
fxm = Y > 0


def by(name, x, mask=fxm, q=(1 / 3, 2 / 3)):
    xs = x[mask]
    e = err[mask]
    cuts = np.quantile(xs, q)
    g = np.digitize(xs, cuts)
    tab = np.array([[np.sum((g == i) & e), np.sum((g == i) & ~e)] for i in range(len(q) + 1)])
    p = chi2_contingency(tab)[1] if (tab.sum(1) > 0).all() else float("nan")
    print(f"   {name:42s} " + "  ".join(f"{tab[i, 0] / tab[i].sum():.3f} (n {tab[i].sum()})" for i in range(len(tab)))
          + f"   p {p:.3f}")


im = {k: np.array([float(geo[f][k]) for f in FILES]) for k in ("std", "frac_black", "sharpness", "mean")}
by("contrast (pixel SD) low / mid / high", im["std"])
by("black border share low / mid / high", im["frac_black"])
by("sharpness low / mid / high", im["sharpness"])
by("released mask area small / mid / large", area)
side = (cx > 0.5).astype(float)
tab = np.array([[np.sum(fxm & (side == s) & err), np.sum(fxm & (side == s) & ~err)] for s in (0, 1)])
print(f"   {'mask centre in left / right half of image':42s} " + "  ".join(
    f"{tab[i, 0] / tab[i].sum():.3f} (n {tab[i].sum()})" for i in range(2)) + f"   p {chi2_contingency(tab)[1]:.3f}")
two = np.array([int(folds[f]["n_femurs_in_xray"]) == 2 for f in FILES])
tab = np.array([[np.sum(fxm & (two == s) & err), np.sum(fxm & (two == s) & ~err)] for s in (False, True)])
print(f"   {'one-femur / two-femur x-ray':42s} " + "  ".join(
    f"{tab[i, 0] / tab[i].sum():.3f} (n {tab[i].sum()})" for i in range(2)) + f"   p {chi2_contingency(tab)[1]:.3f}")
print()

# 6 ----------------------------------------------------------------------------------------------------------------
print("6. Grade errors against the released outline (within location; outline-only model fitted on the other four parts)")
for name, lo, hi in [("Garden", 1, 2), ("Evans", 3, 4)]:
    m = np.isin(Y, [lo, hi])
    X = np.column_stack([np.log(bh + 1e-6), np.log(area + 1e-6), cy, np.abs(cx - 0.5)])
    geo_hi = np.zeros(len(FILES))
    for k in range(5):
        tr, te = m & (FOLD != k), m & (FOLD == k)
        lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[tr], (Y[tr] == hi).astype(int))
        geo_hi[te] = lr.predict_proba(X[te])[:, 1]
    gpred = np.where(geo_hi >= 0.5, hi, lo)
    graded = m & np.isin(D, [lo, hi])
    ge = graded & (D != Y)
    print(f"   {name}: outline-only grade accuracy {np.mean(gpred[m] == Y[m]):.3f} (balanced), AUC {auc((Y[m] == hi).astype(int), geo_hi[m]):.3f}")
    print(f"      network grade errors {int(ge.sum())}: the outline also points to the network's (wrong) grade in "
          f"{int((ge & (gpred == D)).sum())}; network right {int((graded & (D == Y)).sum())}, of which the outline points "
          f"wrong in {int((graded & (D == Y) & (gpred != Y)).sum())}")
    for c in (lo, hi):
        mm = graded & (Y == c)
        print(f"      true {CLASS[c]:28s} graded {int(mm.sum()):3d}: right {int((mm & (D == Y)).sum()):3d}; "
              f"median outline height right {np.median(bh[mm & (D == Y)]):.3f} vs wrong {np.median(bh[mm & (D != Y)]) if (mm & (D != Y)).any() else float('nan'):.3f}; "
              f"area right {np.median(area[mm & (D == Y)]):.4f} vs wrong {np.median(area[mm & (D != Y)]) if (mm & (D != Y)).any() else float('nan'):.4f}")
