"""End-to-end smoke test of MaskGeo-Net on SegFormer-B2 (Step 61, Analysis/33) in scripts/train_net.py (CPU).

On the synthetic dataset of tests/synthetic_data.py (384 x 256 images), without downloads (random weights), it runs the
two runs exactly as named in kaggle/runs.json (A3_segformer, S09_segformer_plainhead), shortened to 2 epochs on 2 folds
with their extra tests. Each must train AND predict and write every output file; the network must be the SegFormer trunk.

    python tests/smoke_train_segformer.py --work /tmp/smoke_segformer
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

RUNS = ("A3_segformer", "S09_segformer_plainhead")
KEEP = ("--net", "--slg-scales", "--extra-tests", "--seed", "--selfpretrain-epochs", "--elr")


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def launcher_args(spec: list[str]) -> list[str]:
    """The run's own options from runs.json, minus size, epochs, batch, folds and GPUs (set by the smoke test)."""
    out, i = [], 0
    while i < len(spec):
        a = spec[i]
        flag = a in ("--elr",)
        if a in KEEP:
            if a == "--selfpretrain-epochs":
                out += [a, "1", "--selfpretrain-max-steps", "2"]
            else:
                out += [a] if flag else [a, spec[i + 1]]
        i += 1 if flag else 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_segformer")
    ap.add_argument("--only", default="", help="comma-separated subset of the two run names")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache")]
    for name in RUNS:
        if a.only and name not in a.only.split(","):
            continue
        spec = runs[name]["args"]
        own = launcher_args(spec)
        out = root / "results" / name
        rc = run([*common, *own, "--epochs", "2", "--folds", "0,1", "--gpus", "cpu,cpu", "--out", str(out)])
        assert rc == 0, f"{name}: exit code {rc}; see {root / 'work' / name / 'logs'}"
        res = json.loads((out / "metrics.json").read_text())
        assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
        assert "test_ensemble" in res and res["oof"]["n"] == 12
        for k in (0, 1):
            fd = out / "folds" / f"fold{k}"
            meta = json.loads((fd / "fold_meta.json").read_text())
            for fn in ("oof.csv", "test.csv", "oof_deletion.csv", "train_curve.csv"):
                assert (fd / fn).exists(), fd / fn
            assert (fd / "oof_oracle.csv").exists() == (name == "A3_segformer")
            assert "mit_b2" in json.dumps(meta), meta
        print(f"ok  {name}: 2-fold run trains and predicts on the SegFormer trunk")
    print("all smoke checks of MaskGeo-Net on SegFormer-B2 passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
