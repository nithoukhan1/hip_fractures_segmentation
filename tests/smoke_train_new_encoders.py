"""End-to-end smoke test of the new-encoder runs (Step 69, Analysis/41) in scripts/train_net.py (CPU, ~15 min).

On the synthetic dataset of tests/synthetic_data.py, without downloads (random weights), it runs the four runs exactly
as named in kaggle/runs.json (A3_swinb, A3_mambavision, S10_swinb, S10_mambavision), shortened to 2 epochs on 2 folds
with their extra tests. Each must train AND predict, write every output file (MaskGeo-Net also its oracle test) and
record the encoder it was built on. Needs the mambavision package (pip install mambavision==1.2.0 --no-deps, einops).

    python tests/smoke_train_new_encoders.py --work /tmp/smoke_new_encoders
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

RUNS = ("A3_swinb", "A3_mambavision", "S10_swinb", "S10_mambavision")
KEEP = ("--net", "--slg-scales", "--extra-tests", "--seed")


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def launcher_args(spec: list[str]) -> list[str]:
    """The run's own options from runs.json, minus size, epochs, batch, folds and GPUs (set by the smoke test)."""
    out, i = [], 0
    while i < len(spec):
        a = spec[i]
        flag = False
        if a in KEEP:
            out += [a] if flag else [a, spec[i + 1]]
        i += 1 if flag else 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_new_encoders")
    ap.add_argument("--only", default="", help="comma-separated subset of the four run names")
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
            files = ["oof.csv", "test.csv", "oof_deletion.csv", "train_curve.csv"]
            files += ["oof_oracle.csv"] if name.startswith("A3_") else []
            for fn in files:
                assert (fd / fn).exists(), fd / fn
            assert own[own.index("--net") + 1] in json.dumps(meta), (name, "net not recorded in fold meta")
            assert "lossmc" not in meta
        print(f"ok  {name}: 2-fold run trains, predicts and records its option")
    print("all smoke checks of the new-encoder runs passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
