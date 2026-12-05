"""End-to-end smoke test of the three models of Analysis/17 section 9 in scripts/train_net.py (CPU, about 15 min).

On the synthetic dataset of tests/synthetic_data.py (384 x 256 images), without downloads (random weights), it checks
for each run exactly as named in kaggle/runs.json:
  1. the pre-flight of the network at the synthetic size;
  2. a 2-fold run with the test set and the deletion test: it must train AND predict, write every output file and its
     fold meta; the Peer-Distilled Fracture Network must also log the distillation weight ramp and write the peer and
     pair rows with their own thresholds; the RAD-DINO U-Net must log its slower encoder learning rate.

    python tests/smoke_train_three_nets.py --work /tmp/smoke_three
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

NETS = {"DINO": "m0:convnext_tiny.dinov3_lvd1689m", "RAD": "vit:rad-dino",
        "PDN": "pdn:convnext_tiny.dinov3_lvd1689m:mit_b2"}


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_three")
    ap.add_argument("--only", default="", help="comma-separated subset of DINO, RAD, PDN")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache")]
    results = root / "results"
    todo = [k for k in NETS if not a.only or k in a.only.split(",")]
    for key in todo:
        net = NETS[key]
        out = results / f"{key}_CHECK"
        assert run([*common, "--check-nets", net, "--gpus", "cpu", "--out", str(out)]) == 0, key
        rep = json.loads((out / "net_check.json").read_text())
        assert rep["nets"][0]["ok"] and rep["nets"][0]["est_fold_min"] > 0, rep
        print(f"ok  {key} pre-flight")

        out = results / f"{key}_RUN"
        extra = ["--tf-epochs", "1"] if key == "PDN" else []
        rc = run([*common, "--net", net, "--epochs", "2", *extra, "--folds", "0,1", "--gpus", "cpu,cpu",
                  "--extra-tests", "deletion", "--out", str(out)])
        assert rc == 0, f"{key}: exit code {rc}; see {root / 'work' / f'{key}_RUN' / 'logs'}"
        res = json.loads((out / "metrics.json").read_text())
        assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
        assert "test_ensemble" in res and res["oof"]["n"] == 12
        want = {"deletion", "deletion_control"} | ({"member_peer", "member_pair"} if key == "PDN" else set())
        assert set(res["tests"]) == want, res["tests"]
        for k in (0, 1):
            fd = out / "folds" / f"fold{k}"
            meta = json.loads((fd / "fold_meta.json").read_text())
            assert meta["net"] == net
            for name in ("oof.csv", "test.csv", "oof_deletion.csv", "train_curve.csv"):
                assert (fd / name).exists(), fd / name
            curve = (fd / "train_curve.csv").read_text().splitlines()
            if key == "PDN":
                assert meta["peer"] == "mit_b2" and meta["temperature"] == 2.0 and meta["ramp_epochs"] == 1
                assert "kd_cls" in curve[0] and "peer_ce" in curve[0] and "kd_weight" in curve[0]
                for name in ("oof_member_peer.csv", "oof_member_pair.csv"):
                    assert (fd / name).exists(), fd / name
            if key == "RAD":
                assert meta["encoder"] == "microsoft/rad-dino" and meta["taps"] == [3, 6, 9, 12]
                assert abs(meta["backbone_lr"] - 2e-4 * 0.25) < 1e-12
        if key == "PDN":
            for m in ("member_peer", "member_pair"):
                assert "threshold" in res["tests"][m] and res["tests"][m]["oof"]["n"] == 12
        summary = (out / "summary.md").read_text()
        assert {"PDN": "Peer-Distilled Fracture Network", "RAD": "RAD-DINO U-Net", "DINO": "dinov3"}[key] in summary
        print(f"ok  {key} 2-fold run: trains, predicts, deletion test" + (", peer and pair" if key == "PDN" else ""))
    print("all smoke checks of the three models passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
