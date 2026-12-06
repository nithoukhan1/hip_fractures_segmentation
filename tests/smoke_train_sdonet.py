"""End-to-end smoke test of the Self-Distilled, Outline-Debiased ConvNeXt U-Net (Analysis/18) in scripts/train_net.py
(CPU, about 10 min).

On the synthetic dataset of tests/synthetic_data.py (384 x 256 images), without downloads (random weights), it checks
the runs exactly as named in kaggle/runs.json (the full method and its two one-module variants):
  1. the pre-flight of the network at the synthetic size;
  2. a 2-fold run with the test set and the deletion test: it must train AND predict, write every output file and its
     fold meta (outline weights, final distillation weight), and log the self-distillation loss and its weight.

    python tests/smoke_train_sdonet.py --work /tmp/smoke_sdo
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_data import H, W, make_dataset  # noqa: E402

NETS = {"FULL": "sdo:convnext_tiny.fb_in22k_ft_in1k:full", "SD": "sdo:convnext_tiny.fb_in22k_ft_in1k:sd",
        "OW": "sdo:convnext_tiny.fb_in22k_ft_in1k:ow"}


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_sdo")
    ap.add_argument("--only", default="", help="comma-separated subset of FULL, SD, OW")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    named = {r["args"][r["args"].index("--net") + 1] for k, r in runs.items() if k.startswith("N6_")}
    assert named == set(NETS.values()), named
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache")]
    results = root / "results"
    todo = [k for k in NETS if not a.only or k in a.only.split(",")]
    for key in todo:
        net = NETS[key]
        if key == "FULL":
            out = results / f"{key}_CHECK"
            assert run([*common, "--check-nets", net, "--gpus", "cpu", "--out", str(out)]) == 0, key
            rep = json.loads((out / "net_check.json").read_text())
            assert rep["nets"][0]["ok"] and rep["nets"][0]["est_fold_min"] > 0, rep
            print(f"ok  {key} pre-flight")
        out = results / f"{key}_RUN"
        rc = run([*common, "--net", net, "--epochs", "2", "--folds", "0,1", "--gpus", "cpu,cpu",
                  "--extra-tests", "deletion", "--out", str(out)])
        assert rc == 0, f"{key}: exit code {rc}; see {root / 'work' / f'{key}_RUN' / 'logs'}"
        res = json.loads((out / "metrics.json").read_text())
        assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
        assert "test_ensemble" in res and res["oof"]["n"] == 12
        assert set(res["tests"]) == {"deletion", "deletion_control"}, res["tests"]
        for k in (0, 1):
            fd = out / "folds" / f"fold{k}"
            meta = json.loads((fd / "fold_meta.json").read_text())
            assert meta["net"] == net and meta["variant"] == key.lower()
            assert meta["alpha_T"] == (0.0 if key == "OW" else 0.8) and meta["lambda"] == 1.0
            assert "weight_mean" in meta["outline_weights"]
            for name in ("oof.csv", "test.csv", "oof_deletion.csv", "train_curve.csv"):
                assert (fd / name).exists(), fd / name
            curve = (fd / "train_curve.csv").read_text().splitlines()
            assert "sd_ce" in curve[0] and "alpha" in curve[0] and "w_mean" in curve[0], curve[0]
        summary = (out / "summary.md").read_text()
        assert "Self-Distilled, Outline-Debiased ConvNeXt U-Net" in summary
        print(f"ok  {key} 2-fold run: trains, predicts, deletion test")
    print("all smoke checks of the Self-Distilled, Outline-Debiased ConvNeXt U-Net passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
