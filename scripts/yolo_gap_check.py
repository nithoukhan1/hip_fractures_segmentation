"""YOLO gap check (Analysis/15 section 1): where does YOLOv8s-seg lose to the ConvNeXt U-Net, and how much could a
YOLO-based method win back if each gap were closed?

Reads only filed per-femur files (per_case_oof.csv, per_case_test_ensemble.csv). The decision rule is the one used
everywhere: fracture if score >= the run's out-of-fold Youden threshold, class = top class.
Error kinds: missed fracture, false alarm, wrong location, wrong grade.
Counterfactuals (not methods, ceilings):
  * "YOLO, every fracture called": YOLO's top-instance mask and class are used for every fractured femur.
  * "YOLO class with ConvNeXt U-Net detection": fracture/no fracture from the ConvNeXt U-Net, class from YOLO's top
    instance. This is the best a YOLO-based method could do if it fixed detection only.

    python scripts/yolo_gap_check.py > results/analysis/yolo_gap/report.txt
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv, json
from collections import Counter

R = "results/"
LOC = {0: "none", 1: "neck", 2: "neck", 3: "pertrochanteric", 4: "pertrochanteric", 5: "subtrochanteric"}
RUNS = ["S01_yolov8s_seg_1024", "S03_yolo11s_seg_1024", "S09_segformer_b2", "S10_m0_convnext_unet", "N1_segzoom"]
NAMES = {"S01_yolov8s_seg_1024": "YOLOv8s-seg", "S03_yolo11s_seg_1024": "YOLO11s-seg", "S09_segformer_b2": "SegFormer-B2",
         "S10_m0_convnext_unet": "ConvNeXt U-Net", "N1_segzoom": "Segment-and-zoom"}
YOLO, BEST = "S01_yolov8s_seg_1024", "S10_m0_convnext_unet"


def load(run, part):
    fn = {"oof": "per_case_oof.csv", "test ensemble": "per_case_test_ensemble.csv"}[part]
    tau = json.load(open(R + run + "/metrics.json"))["thresholds"]["oof_youden"]
    out = {}
    for r in csv.DictReader(open(R + run + "/" + fn)):
        y, s, t = int(r["cls6_true"]), float(r["score"]), int(r["top_cls6"] or 0)
        d = r.get("dice_top")
        out[r["file"]] = dict(y=y, p=t if s >= tau else 0, top=t, dice=float(d) if d not in (None, "") else None)
    return out, tau


def kind(y, p):
    if y == p: return "correct"
    if y > 0 and p == 0: return "missed fracture"
    if y == 0 and p > 0: return "false alarm"
    return "wrong location" if LOC[y] != LOC[p] else "wrong grade"


def macro_f1(pairs):
    f = []
    for c in range(6):
        tp = sum(1 for y, p in pairs if y == c and p == c)
        fp = sum(1 for y, p in pairs if y != c and p == c)
        fn = sum(1 for y, p in pairs if y == c and p != c)
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(f) / 6


for part in ("oof", "test ensemble"):
    print(f"===== {part}")
    data = {r: load(r, part) for r in RUNS}
    for r, (o, tau) in data.items():
        c = Counter(kind(v["y"], v["p"]) for v in o.values())
        fr = [v for v in o.values() if v["y"] > 0]
        miss = [v for v in fr if v["p"] == 0]
        dice = sum((v["dice"] or 0) if v["p"] > 0 else 0 for v in fr) / len(fr)
        oracle = sum(v["dice"] or 0 for v in fr) / len(fr)
        mf1 = macro_f1([(v["y"], v["p"]) for v in o.values()])
        print(f"{NAMES[r]}: threshold {tau:.3f}; femurs {len(o)}; correct {c['correct']}; macro-F1 {mf1:.3f}; "
              f"missed fracture {c['missed fracture']}, false alarm {c['false alarm']}, wrong location {c['wrong location']}, "
              f"wrong grade {c['wrong grade']}")
        print(f"    Dice (missed = 0) {dice:.3f}; Dice if every fracture were called {oracle:.3f}; "
              f"missed by true class {dict(sorted(Counter(v['y'] for v in miss).items()))}")
    a, b = data[YOLO][0], data[BEST][0]
    both = [k for k in a if a[k]["y"] > 0 and a[k]["p"] > 0 and b[k]["p"] > 0]
    print(f"Fractured femurs both YOLOv8s-seg and ConvNeXt U-Net call: {len(both)}")
    print(f"    Dice YOLOv8s-seg {sum(a[k]['dice'] or 0 for k in both) / len(both):.3f} vs ConvNeXt U-Net "
          f"{sum(b[k]['dice'] or 0 for k in both) / len(both):.3f}")
    print(f"    class right YOLOv8s-seg {sum(a[k]['p'] == a[k]['y'] for k in both)} vs ConvNeXt U-Net "
          f"{sum(b[k]['p'] == b[k]['y'] for k in both)}")
    hyb = [(a[k]["y"], a[k]["top"] if b[k]["p"] > 0 else 0) for k in a]
    print(f"Ceiling 'YOLO class with ConvNeXt U-Net detection': correct {sum(y == p for y, p in hyb)} of {len(hyb)}, "
          f"macro-F1 {macro_f1(hyb):.3f} (ConvNeXt U-Net itself {macro_f1([(v['y'], v['p']) for v in b.values()]):.3f})")
