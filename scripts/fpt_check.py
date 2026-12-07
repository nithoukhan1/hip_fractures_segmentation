"""Check of the Fracture-Pretrained ConvNeXt U-Net (Analysis/19 section 9): did the wrist-fracture pretraining fix the
errors it was aimed at (missed fractures and location errors)? Same checks as scripts/sdo_check.py (Analysis/18
section 9.3); reads only filed files.

For each run against the ConvNeXt U-Net (S10_m0_convnext_unet), out of fold (1,043 femurs):
  1. errors by kind and per-class F1;
  2. the 79 systematic errors of the ConvNeXt U-Net (made by >= 22 of the 28 earlier runs): how many each run fixes,
     and how many new errors it makes on femurs the ConvNeXt U-Net got right;
  3. confidence: errors made with probability > .9 (the memorisation signature);
  4. grade errors where the released outline points to the network's (wrong) grade (the size shortcut);
  5. training: class loss on the training femurs (hard labels) at epochs 20 and 60, fold means.

    python scripts/fpt_check.py > results/analysis/N7_fpt_check/report.txt
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv
import json
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

R = "results/"
BASE = "S10_m0_convnext_unet"
RUNS = [BASE, "A1_m0_deletion", "N7_fracture_pretrained"]
EARLIER = ["S01_yolov8s_seg_1024", "S02_yolov8s_seg_640", "S03_yolo11s_seg_1024", "S04_densenet121",
           "S05_efficientnet_b4", "S06_convnext_tiny", "S07_unet_r34", "S08_deeplabv3p_r34", "S09_segformer_b2",
           "S10_m0_convnext_unet", "A1_m0_deletion", "A2_region", "A3_geometry", "A4_hierarchy", "A5_shared_grade",
           "A6_slgnet", "R1_aasn", "R2_random_ref", "R3_nearest_ref", "R4_refrac", "R5_concat", "R6a_no_align",
           "R6b_affine", "R7_partner", "N1_segzoom", "N2_bgc_full", "N2_bgc_train", "N3_fracyolo_predict"]
NAME = {BASE: "ConvNeXt U-Net", "A1_m0_deletion": "ConvNeXt U-Net, 2nd training",
        "N7_fracture_pretrained": "Fracture-Pretrained ConvNeXt U-Net"}
LOC = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}


def rows(run):
    return {r["file"]: r for r in csv.DictReader(open(f"{R}{run}/per_case_oof.csv"))}


base = rows(BASE)
FILES = sorted(base)
Y = np.array([int(base[f]["cls6_true"]) for f in FILES])
FOLD = np.array([int(base[f]["fold"]) for f in FILES])


def decide(run):
    r = rows(run)
    t = json.load(open(f"{R}{run}/metrics.json"))["thresholds"]["oof_youden"]
    return np.array([int(float(r[f]["top_cls6"] or 0)) if float(r[f]["score"]) >= t else 0 for f in FILES])


def prob_of(run, d):
    r = rows(run)
    out = []
    for f, c in zip(FILES, d):
        s = float(r[f]["score"])
        out.append(1 - s if c == 0 else float(r[f][f"conf_{c}"] or 0))
    return np.array(out)


def kinds(y, p):
    c = Counter()
    for a, b in zip(y, p):
        if a == b:
            continue
        c["missed" if a > 0 and b == 0 else "false alarm" if a == 0 else
          "location" if LOC[a] != LOC[b] else "grade"] += 1
    return c


wrong = sum((decide(r) != Y).astype(int) for r in EARLIER)
DB = decide(BASE)
syst = (DB != Y) & (wrong >= 22)
eda = {r["file"]: r for r in csv.DictReader(open("EDA/per_image_stats.csv")) if r["split"] in ("train", "val")}


def fl(v):
    return float(v) if v not in ("", None) else float("nan")


geo = np.array([[fl(eda[f][k]) for k in ("mask_bh", "mask_area_frac", "mask_cy", "mask_cx")] for f in FILES])
with np.errstate(divide="ignore", invalid="ignore"):  # healthy femurs have no outline (unused below)
    X = np.column_stack([np.log(geo[:, 0]), np.log(geo[:, 1]), geo[:, 2], np.abs(geo[:, 3] - 0.5)])
outline_grade = np.zeros(len(FILES), int)
for lo, hi in ((1, 2), (3, 4)):
    m = np.isin(Y, [lo, hi])
    for k in range(5):
        tr, te = m & (FOLD != k), m & (FOLD == k)
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X[tr], (Y[tr] == hi).astype(int))
        outline_grade[te] = np.where(lr.predict_proba(X[te])[:, 1] >= 0.5, hi, lo)

print("FRACTURE-PRETRAINED CONVNEXT U-NET: WHAT THE WRIST PRETRAINING DID (out of fold, 1,043 femurs)")
print(f"systematic errors of the ConvNeXt U-Net (made by >= 22 of the 28 earlier runs): {int(syst.sum())}\n")
hdr = "run                                              macroF1 correct missed falseAl locat grade | per-class F1          | syst fixed  new errors  errors p>.9  grade errors: outline agrees"
print(hdr)
for run in RUNS:
    d = decide(run)
    k = kinds(Y, d)
    f1 = f1_score(Y, d, labels=range(6), average=None, zero_division=0)
    err = d != Y
    conf = prob_of(run, d)
    ge = err & (Y > 0) & (d > 0) & np.array([LOC[a] == LOC[b] for a, b in zip(Y, d)]) & np.isin(Y, [1, 2, 3, 4])
    print(f"{NAME[run]:48s} {f1_score(Y, d, labels=range(6), average='macro'):.3f}  {int((~err).sum()):5d}  "
          f"{k['missed']:5d}  {k['false alarm']:5d}  {k['location']:4d}  {k['grade']:4d} | "
          + " ".join(f"{v:.2f}" for v in f1)
          + f" | {int((syst & ~err).sum()):4d}  {int((err & (DB == Y)).sum()):9d}  {int((err & (conf > 0.9)).sum()):10d}"
          f"  {int((ge & (outline_grade == d)).sum()):3d} of {int(ge.sum())}")

print("\nTraining class loss on the training femurs with the hard labels (fold means; ConvNeXt U-Net for reference)")
for run in RUNS:
    vals = {}
    for e in (20, 60):
        v = []
        for k in range(5):
            for r in csv.DictReader(open(f"{R}{run}/folds/fold{k}/train_curve.csv")):
                if int(r["epoch"]) == e:
                    v.append(float(r["ce"]))
        vals[e] = np.mean(v)
    print(f"   {NAME[run]:48s} epoch 20: {vals[20]:.4f}   epoch 60: {vals[60]:.4f}")

print("\nMissed fractures and location errors by true class (the errors the method aims at)")
for run in RUNS:
    d = decide(run)
    miss = Counter(int(a) for a, b in zip(Y, d) if a > 0 and b == 0)
    loc = Counter(int(a) for a, b in zip(Y, d) if a > 0 and b > 0 and LOC[a] != LOC[b])
    print(f"   {NAME[run]:48s} missed {dict(sorted(miss.items()))}  location {dict(sorted(loc.items()))}")

meta = json.load(open(f"{R}N7_fracture_pretrained/pretrain/pretrain_meta.json"))
prep = json.load(open(f"{R}N7_fracture_pretrained/pretrain/prepare_summary.json"))
print(f"\nWrist stage: {prep['images']} images ({prep['split']}), {prep['fracture_boxes']} fracture boxes, "
      f"patients known {prep['patients_known']} (0 = held-out split by image, not by child); final epoch "
      f"{meta['final']}; {meta['minutes']} min")
