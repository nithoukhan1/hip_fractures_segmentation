"""Weak-spot check (Analysis/16 sections 1-2): what every filed method got wrong, what each one fixed, and how much
room is left out of fold. Reads only filed per-femur files (per_case_oof.csv) and each run's out-of-fold threshold.

Decision rule as everywhere: fracture if score >= the run's out-of-fold Youden threshold, class = top class.
Error kinds: missed fracture, false alarm, wrong location (neck / pertrochanteric / subtrochanteric), wrong grade.

Sections of the report:
  1. per run: macro-F1, errors by kind, per-class F1 (all 28 five-fold runs);
  2. per femur: how many of the 28 runs get it right; femurs no run gets right and what the runs say instead;
  3. ConvNeXt U-Net confusion matrix and its errors split by the confusion that causes them;
  4. ceilings from combining saved predictions (not methods): average of the probabilities of pre-named sets of runs
     (threshold refitted out of fold on the average), with a bootstrap by x-ray against the ConvNeXt U-Net.

    python scripts/weak_spot_check.py > results/analysis/weak_spots/report.txt
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv
import json
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_curve

R = "results/"
RUNS = ["S01_yolov8s_seg_1024", "S02_yolov8s_seg_640", "S03_yolo11s_seg_1024", "S04_densenet121", "S05_efficientnet_b4",
        "S06_convnext_tiny", "S07_unet_r34", "S08_deeplabv3p_r34", "S09_segformer_b2", "S10_m0_convnext_unet",
        "A1_m0_deletion", "A2_region", "A3_geometry", "A4_hierarchy", "A5_shared_grade", "A6_slgnet", "R1_aasn",
        "R2_random_ref", "R3_nearest_ref", "R4_refrac", "R5_concat", "R6a_no_align", "R6b_affine", "R7_partner",
        "N1_segzoom", "N2_bgc_full", "N2_bgc_train", "N3_fracyolo_predict"]
BEST = "S10_m0_convnext_unet"
CLASS = ["no fracture", "neck Garden I-II", "neck Garden III-IV", "pertrochanteric Evans I-II",
         "pertrochanteric Evans III-V", "subtrochanteric"]
LOC = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}
SETS = {  # named from the design, not picked by their result
    "two ConvNeXt U-Net runs (same model, two trainings)": ["S10_m0_convnext_unet", "A1_m0_deletion"],
    "one run of each method family (ConvNeXt U-Net, SLG-Net, RefFrac, segment-and-zoom, Boundary-Guided "
    "Consensus Network, Fracture-Aware Multi-Task YOLO)": ["S10_m0_convnext_unet", "A6_slgnet", "R4_refrac",
                                                           "N1_segzoom", "N2_bgc_full", "N3_fracyolo_predict"],
    "the 20 networks that draw a mask with a ConvNeXt, ResNet or MiT encoder, plus DenseNet-121": [
        "S04_densenet121", "S07_unet_r34", "S08_deeplabv3p_r34", "S09_segformer_b2", "S10_m0_convnext_unet",
        "A1_m0_deletion", "A2_region", "A3_geometry", "A4_hierarchy", "A5_shared_grade", "A6_slgnet", "R1_aasn",
        "R2_random_ref", "R3_nearest_ref", "R4_refrac", "R5_concat", "R7_partner", "N1_segzoom", "N2_bgc_full",
        "N2_bgc_train"],
}


def rows(run):
    return {r["file"]: r for r in csv.DictReader(open(R + run + "/per_case_oof.csv"))}


base = rows(BEST)
FILES = sorted(base)
Y = np.array([int(base[f]["cls6_true"]) for f in FILES])
XRAY = np.array([f.split("_")[0] for f in FILES])


def decisions(run):
    r = rows(run)
    tau = json.load(open(R + run + "/metrics.json"))["thresholds"]["oof_youden"]
    return np.array([int(float(r[f]["top_cls6"] or 0)) if float(r[f]["score"]) >= tau else 0 for f in FILES])


def kinds(y, p):
    c = Counter()
    for a, b in zip(y, p):
        if a == b:
            c["correct"] += 1
        elif a > 0 and b == 0:
            c["missed"] += 1
        elif a == 0:
            c["false alarm"] += 1
        elif LOC[a] != LOC[b]:
            c["location"] += 1
        else:
            c["grade"] += 1
    return c


def averaged(runs):
    S, C = [], []
    for run in runs:
        r = rows(run)
        S.append([float(r[f]["score"]) for f in FILES])
        c = np.array([[float(r[f][f"conf_{k}"] or 0) for k in range(1, 6)] for f in FILES])
        C.append(c / np.clip(c.sum(1, keepdims=True), 1e-9, None))
    s, c = np.mean(S, 0), np.mean(C, 0)
    fpr, tpr, th = roc_curve(Y > 0, s)
    tau = th[np.argmax(tpr - fpr)]
    return np.where(s >= tau, c.argmax(1) + 1, 0)


def boot(pa, pb, n=2000, seed=2026):
    ux = np.unique(XRAY)
    idx = {u: np.where(XRAY == u)[0] for u in ux}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(ux, len(ux))])
        d.append(f1_score(Y[s], pa[s], average="macro") - f1_score(Y[s], pb[s], average="macro"))
    d = np.array(d)
    return np.percentile(d, [2.5, 97.5]), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


P = {run: decisions(run) for run in RUNS}
print("WEAK-SPOT CHECK, out of fold (1,043 femurs, 701 x-rays), 28 five-fold runs\n")
print("1. Per run: macro-F1, errors by kind, per-class F1 (" + ", ".join(CLASS) + ")")
print(f"{'run':24s} macroF1 correct missed falseAl location grade | per-class F1")
for run in RUNS:
    c = kinds(Y, P[run])
    f = f1_score(Y, P[run], average=None, labels=range(6))
    print(f"{run:24s} {f1_score(Y, P[run], average='macro'):.3f}   {c['correct']:4d}  {c['missed']:4d}  "
          f"{c['false alarm']:4d}  {c['location']:4d}  {c['grade']:4d} | " + " ".join(f"{x:.2f}" for x in f))

M = np.stack([P[r] for r in RUNS])
right = (M == Y).sum(0)
n = len(RUNS)
print(f"\n2. Per femur: right in all {n} runs {(right == n).sum()}, in none {(right == 0).sum()}, in some "
      f"{((right > 0) & (right < n)).sum()}; best-run-per-femur accuracy {(right > 0).mean():.3f}")
for c in range(6):
    m = Y == c
    print(f"   {CLASS[c]:28s} n={m.sum():4d}  no run right {(right[m] == 0).sum():3d}  "
          f"at most a quarter right {(right[m] <= n // 4).sum():3d}  most runs right {(right[m] > n / 2).sum():4d}")
agree = Counter()
for i in np.where(right == 0)[0]:
    top, cnt = Counter(M[:, i]).most_common(1)[0]
    agree["at least 80% of runs give the same other answer" if cnt >= 0.8 * n else "runs split"] += 1
print("   femurs no run gets right:", dict(agree))

print(f"\n3. ConvNeXt U-Net confusion matrix (rows = reference, columns = prediction; order as above)")
cm = confusion_matrix(Y, P[BEST], labels=range(6))
print(cm)
pairs = {"Garden I-II <-> III-IV": cm[1, 2] + cm[2, 1], "Evans I-II <-> III-V": cm[3, 4] + cm[4, 3],
         "neck <-> pertrochanteric": cm[1:3, 3:5].sum() + cm[3:5, 1:3].sum(),
         "subtrochanteric <-> other location": cm[5, 1:5].sum() + cm[1:5, 5].sum(),
         "missed": cm[1:, 0].sum(), "false alarm": cm[0, 1:].sum()}
tot = sum(pairs.values())
for k, v in pairs.items():
    print(f"   {k:36s} {v:3d}  ({v / tot:.0%} of {tot} errors)")

print("\n4. Ceilings from averaging saved probabilities (not methods); bootstrap by x-ray against ConvNeXt U-Net")
for name, runs in SETS.items():
    p = averaged(runs)
    ci, pv = boot(p, P[BEST])
    print(f"   {name}\n      macro-F1 {f1_score(Y, p, average='macro'):.3f}, accuracy {(p == Y).mean():.3f}; "
          f"difference {f1_score(Y, p, average='macro') - f1_score(Y, P[BEST], average='macro'):+.3f} "
          f"(95% {ci[0]:+.3f} to {ci[1]:+.3f}, p {pv:.3f}); per-class F1 "
          + " ".join(f"{x:.2f}" for x in f1_score(Y, p, average=None, labels=range(6))))
mv = np.array([Counter(M[:, i]).most_common(1)[0][0] for i in range(len(Y))])
print(f"   majority vote of all {n} runs: macro-F1 {f1_score(Y, mv, average='macro'):.3f}, accuracy {(mv == Y).mean():.3f}")
