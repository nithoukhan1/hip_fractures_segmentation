#!/usr/bin/env python3
"""Seed ensemble of filed runs of one model (Analysis/22 section 3.2, secondary result): a derived run folder that
scripts/run_stats.py can read like any filed run. No training, no GPU.

For each femur, the fracture score and the five fracture-class probabilities (conf_1 .. conf_5) of the members are
averaged: out of fold from per_case_oof.csv, on the test set from per_case_test_ensemble.csv (each member's own
5-model ensemble). top_cls6 = the most probable fracture class, top_conf = the averaged fracture score, and the OOF
threshold is fitted again (Youden) on the averaged out-of-fold scores, the rule of every run. The mask, and so Dice,
comes from the first member (as in scripts/run_ensemble.py).

The derived folder is written OUTSIDE results/ by default (it is not a run and is never registered):

    python scripts/seed_ensemble.py A3_geometry A3_geometry_s3026 A3_geometry_s4026 \\
        --name A3_geometry_seed_ensemble --out <scratch>/results
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import metrics as M  # noqa: E402

FILES = ("per_case_oof.csv", "per_case_test_ensemble.csv")
CONF = [f"conf_{c}" for c in range(1, 6)]


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def average(members: list[list[dict]]) -> list[dict]:
    """Rows of the first member with score, conf_1..5, top_cls6 and top_conf replaced by the members' average."""
    keyed = [{(r["file"], r.get("model", "")): r for r in rows} for rows in members]
    first = members[0]
    out = []
    for r in first:
        k = (r["file"], r.get("model", ""))
        rs = [m.get(k) or next(x for x in m.values() if x["file"] == r["file"]) for m in keyed]
        score = float(np.mean([float(x["score"]) for x in rs]))
        conf = np.mean([[float(x[c]) for c in CONF] for x in rs], axis=0)
        row = dict(r)
        row["score"] = f"{score:.8f}"
        for c, v in zip(CONF, conf):
            row[c] = f"{v:.8f}"
        row["top_cls6"] = str(int(np.argmax(conf)) + 1)
        row["top_conf"] = f"{score:.8f}"
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="filed runs of the same model (results/<RUN>/)")
    ap.add_argument("--name", required=True, help="name of the derived folder")
    ap.add_argument("--out", required=True, help="folder that receives <name>/ (not results/)")
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out) / a.name
    if out.resolve().parent == res.resolve():
        raise SystemExit("--out must not be results/: a seed ensemble is not a run")
    out.mkdir(parents=True, exist_ok=True)
    for fn in FILES:
        members = [read(res / r / fn) for r in a.runs]
        if len({len(m) for m in members}) != 1:
            raise SystemExit(f"{fn}: the runs have different numbers of femurs")
        rows = average(members)
        with open(out / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if fn == "per_case_oof.csv":
            tau = M.youden_threshold([int(r["cls6_true"]) > 0 for r in rows], [float(r["score"]) for r in rows])
    cfg = json.loads((res / a.runs[0] / "config.json").read_text())
    (out / "config.json").write_text(json.dumps({**cfg, "seed_ensemble_of": a.runs}, indent=2))
    (out / "metrics.json").write_text(json.dumps({"run": a.name, "seed_ensemble_of": a.runs,
                                                  "thresholds": {"oof_youden": float(tau)}}, indent=2))
    print(f"written {out} (threshold {tau:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
