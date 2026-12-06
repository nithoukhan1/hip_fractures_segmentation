"""End-to-end smoke test of the Fracture-Pretrained ConvNeXt U-Net (Analysis/19) in scripts/train_net.py (CPU, a few
minutes).

On the synthetic hips of tests/synthetic_data.py (384 x 256 images) and a small fake wrist set in the GRAZPEDWRI-DX
layout (tests/test_fracpretrain.make_source), without downloads (random weights), it runs the arguments of
N7_fracture_pretrained in kaggle/runs.json with a local wrist source and checks that:
  1. the wrist stage prepares the images, trains, and leaves its record in results/<run>/pretrain/;
  2. the pre-flight and both folds start from its weights (fold meta: file, md5, fresh tensors = the class head's
     last layer), train, predict the held-out fold, the test set and the deletion test;
  3. the summary names the method.

    python tests/smoke_train_fracpretrain.py --work /tmp/smoke_fpt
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
from test_fracpretrain import make_source  # noqa: E402

RUN = "N7_fracture_pretrained"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_fpt")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    wrist = make_source(root / "wrist_src", n=10)
    spec = json.loads((REPO / "kaggle" / "runs.json").read_text())[RUN]
    args = list(spec["args"])
    assert args[args.index("--fracture-pretrain") + 1] == "grazpedwri" and "--pretrain-source" not in args
    for flag, value in (("--size", f"{H}x{W}"), ("--epochs", "2"), ("--batch", "4"), ("--folds", "0,1"),
                        ("--gpus", "cpu,cpu")):
        args[args.index(flag) + 1] = value
    out = root / "results" / RUN
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args, "--no-pretrained", "--micro-batch", "2",
           "--preflight-steps", "2", "--data-root", str(data_root), "--folds-csv", str(folds_csv),
           "--cache-dir", str(root / "cache"), "--pretrain-source", str(wrist), "--pretrain-dir", str(root / "prep"),
           "--pretrain-epochs", "1", "--pretrain-batch", "2", "--pretrain-max-steps", "2", "--out", str(out)]
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    assert rc == 0, f"exit code {rc}; see {root / 'work' / RUN / 'logs'}"
    rec = out / "pretrain"
    for name in ("pretrain_log.txt", "prepare_summary.json", "pretrain_curve.csv", "pretrain_meta.json"):
        assert (rec / name).exists(), rec / name
    prep = json.loads((rec / "prepare_summary.json").read_text())
    assert prep["images"] == 10 and prep["findings"]["fracture"] == 5, prep
    weights = root / "work" / RUN / "fracture_pretrained.pt"
    assert weights.exists()
    pf = json.loads((out / "preflight.json").read_text())
    assert pf["ok"] and pf["init_weights"] > 0, pf
    res = json.loads((out / "metrics.json").read_text())
    assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
    assert "test_ensemble" in res and res["oof"]["n"] == 12
    assert set(res["tests"]) == {"deletion", "deletion_control"}, res["tests"]
    for k in (0, 1):
        fd = out / "folds" / f"fold{k}"
        meta = json.loads((fd / "fold_meta.json").read_text())
        assert meta["init_weights"] == str(weights) and len(meta["init_weights_md5"]) == 32, meta
        assert sorted(meta["init_fresh_tensors"]) == ["body.classification_head.fc.bias",
                                                     "body.classification_head.fc.weight"]
        for name in ("oof.csv", "test.csv", "oof_deletion.csv", "train_curve.csv"):
            assert (fd / name).exists(), fd / name
    assert "Fracture-Pretrained ConvNeXt U-Net" in (out / "summary.md").read_text()
    print("all smoke checks of the Fracture-Pretrained ConvNeXt U-Net passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
