"""End-to-end smoke test of the Weak-Spot-Targeted Fracture Network in scripts/train_net.py (CPU, a few minutes).

On the synthetic dataset of tests/synthetic_data.py (384 x 256 images), without downloads, it checks:
  1. the pre-flight of wst:<ConvNeXt-T>:full at the full synthetic size;
  2. a 2-fold run with the test set, teacher forcing, intensity augmentation and the oracle and deletion tests: it must
     train AND predict (the YOLO run of 2026-12-04 trained and then failed before predicting), write every output file,
     the per-fold A50, the members' own results with their own thresholds, and the evidence-gated score;
  3. the ablation variants nozoom and nogate (1 fold, 1 epoch).

    python tests/smoke_train_wstnet.py --work /tmp/smoke_wst
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_data import H, W, make_dataset  # noqa: E402

ARCH = "convnext_tiny.fb_in22k_ft_in1k"


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_wst")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--zoom-window", "128", "--zoom-input", "64", "--data-root", str(data_root), "--folds-csv",
              str(folds_csv), "--cache-dir", str(root / "cache")]
    results = root / "results"
    net = f"wst:{ARCH}:full"

    out = results / "WST_CHECK"
    assert run([*common, "--check-nets", net, "--gpus", "cpu", "--out", str(out)]) == 0
    rep = json.loads((out / "net_check.json").read_text())
    assert rep["nets"][0]["ok"] and rep["nets"][0]["est_fold_min"] > 0, rep
    print("ok  pre-flight")

    out = results / "WST_RUN"
    rc = run([*common, "--net", net, "--epochs", "2", "--tf-epochs", "1", "--folds", "0,1", "--gpus", "cpu,cpu",
              "--extra-tests", "oracle,deletion", "--out", str(out)])
    assert rc == 0, f"exit code {rc}; see {root / 'work' / 'WST_RUN' / 'logs'}"
    res = json.loads((out / "metrics.json").read_text())
    assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
    assert "test_ensemble" in res and res["oof"]["n"] == 12
    assert set(res["tests"]) == {"oracle", "deletion", "deletion_control", "member_whole", "member_zoom"}, res["tests"]
    for m in ("member_whole", "member_zoom"):
        assert "threshold" in res["tests"][m] and res["tests"][m]["oof"]["n"] == 12
    for k in (0, 1):
        fd = out / "folds" / f"fold{k}"
        meta = json.loads((fd / "fold_meta.json").read_text())
        assert meta["net"] == net and meta["a50_pixels"] > 1 and meta["aug_prob"] == 0.5 and meta["smooth"] == 0.1
        for name in ("oof.csv", "test.csv", "oof_member_whole.csv", "oof_member_zoom.csv", "oof_oracle.csv",
                     "oof_deletion.csv", "oof_zoom.csv", "train_curve.csv"):
            assert (fd / name).exists(), fd / name
        curve = (fd / "train_curve.csv").read_text()
        assert "ce_whole" in curve and "ce_zoom" in curve and "tf_prob" in curve
    # the evidence gate: a femur without a drawn fracture scores 0
    with open(out / "per_case_oof.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    for r in rows:
        if int(float(r["area_top"] or 0)) == 0:
            assert float(r["score"]) == 0.0, r
    summary = (out / "summary.md").read_text()
    assert "Weak-Spot-Targeted Fracture Network full" in summary
    for name in ("per_case_oof.csv", "per_case_test_ensemble.csv", "per_case_oof_member_whole.csv",
                 "per_case_test_ensemble_member_zoom.csv", "per_case_oof_zoom.csv"):
        assert (out / name).exists(), name
    print("ok  2-fold run: trains, predicts, tests, members, gate")

    for variant in ("nozoom", "nogate"):
        o = results / f"WST_{variant}"
        assert run([*common, "--net", f"wst:{ARCH}:{variant}", "--epochs", "1", "--folds", "0", "--no-test",
                    "--gpus", "cpu", "--out", str(o)]) == 0, variant
        r0 = json.loads((o / "metrics.json").read_text())
        assert r0["folds_completed"] == [0]
        assert ("member_zoom" in r0.get("tests", {})) == (variant != "nozoom"), variant
        meta = json.loads((o / "folds" / "fold0" / "fold_meta.json").read_text())
        assert meta["aug_prob"] == (0.0 if variant == "nogate" else 0.5)
    print("ok  ablation variants")
    print("all Weak-Spot-Targeted Fracture Network smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
