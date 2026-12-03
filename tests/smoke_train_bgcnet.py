"""End-to-end smoke test of the Boundary-Guided Consensus Network in scripts/train_net.py (CPU, a few minutes).

On the synthetic dataset of tests/synthetic_data.py (384 x 256 images), without downloads, it checks:
  1. the pre-flight of bgc:<ConvNeXt-T>:full (sized with the cross-scale pass on);
  2. a 2-fold run of the full method with the test set and the deletion test, long enough for the teacher's
     correction to start (3 epochs, onset at 40%): every output file, the loss parts in train_curve.csv, the saved
     model = the teacher, the settings in fold_meta.json and summary.md;
  3. a fold-0 run of the training-only variant (--no-test).

    python tests/smoke_train_bgcnet.py --work /tmp/smoke_bgc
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
    ap.add_argument("--work", default="/tmp/smoke_bgc")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache")]
    results = root / "results"

    out = results / "BGC_CHECK"
    assert run([*common, "--check-nets", f"bgc:{ARCH}:full", "--gpus", "cpu", "--out", str(out)]) == 0
    rep = json.loads((out / "net_check.json").read_text())
    assert rep["nets"][0]["ok"] and rep["nets"][0]["est_fold_min"] > 0, rep
    print("ok  pre-flight")

    net = f"bgc:{ARCH}:full"
    out = results / "BGC_RUN"
    rc = run([*common, "--net", net, "--epochs", "3", "--warmup-epochs", "1", "--folds", "0,1", "--gpus", "cpu,cpu",
              "--extra-tests", "deletion", "--out", str(out)])
    assert rc == 0, f"exit code {rc}; see {root / 'work' / 'BGC_RUN' / 'logs'}"
    res = json.loads((out / "metrics.json").read_text())
    assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
    assert "test_ensemble" in res and set(res["tests"]) == {"deletion", "deletion_control"}
    meta = json.loads((out / "folds" / "fold0" / "fold_meta.json").read_text())
    assert meta["net"] == net and meta["variant"] == "full" and meta["saved_model"] == "teacher", meta
    assert meta["settings"]["band"] == 12 and meta["correction_onset_step"] > 0, meta
    with open(out / "folds" / "fold0" / "train_curve.csv", newline="") as f:
        curve = list(csv.DictReader(f))
    for col in ("seg_bce", "sdm", "bnd", "bdou", "aux_seg", "aux_bnd", "corrected_share"):
        assert col in curve[0], col
    assert "cons" in curve[-1] and curve[-1]["cons"] not in ("", None), curve[-1]  # consistency after the onset
    summary = (out / "summary.md").read_text()
    assert "Boundary-Guided Consensus Network full" in summary
    for name in ("per_case_oof.csv", "per_case_test.csv", "per_case_test_ensemble.csv",
                 "per_case_oof_deletion.csv"):
        assert (out / name).exists(), name
    weights = root / "work" / "BGC_RUN" / "weights" / "fold0.pt"
    assert weights.exists()
    import torch

    from femurseg.nets import build_net, parse_net

    model = build_net(parse_net(net), pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))  # loads as eval_fracatlas does
    print("ok  2-fold run of the full method with the test set and the deletion test")

    out = results / "BGC_TRAIN"
    assert run([*common, "--net", f"bgc:{ARCH}:train", "--epochs", "3", "--warmup-epochs", "1", "--folds", "0",
                "--no-test", "--gpus", "cpu", "--out", str(out)]) == 0
    res = json.loads((out / "metrics.json").read_text())
    assert res["folds_completed"] == [0] and "test_ensemble" not in res
    meta = json.loads((out / "folds" / "fold0" / "fold_meta.json").read_text())
    assert meta["variant"] == "train" and not meta["freq"] and not meta["edge"] and meta["consensus"]
    print("ok  training-only variant")
    print("all Boundary-Guided Consensus Network smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
