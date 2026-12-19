"""End-to-end smoke test of the language-guided runs (Step 71, Analysis/43) in scripts/train_net.py (CPU, ~5 min).

On the synthetic dataset of tests/synthetic_data.py, without downloads, it runs the two runs as named in
kaggle/runs.json, shortened to 2 epochs on 2 folds with their extra tests:

* ``A3_text`` (MaskGeo-Net with the class-definition text head) exactly as listed; with --no-pretrained the text head
  uses fixed random unit vectors in place of the MedSigLIP text embeddings (textguide.class_text_embeddings).
* ``S12_medsiglip`` (plain MedSigLIP image classifier) with its network swapped from ``cls:medsiglip_448`` to the
  small test configuration ``cls:medsiglip_tiny`` (same code path, 3 layers of width 64), because the full 400M-
  parameter vision tower is too slow on a CPU. Its own size (448 x 448) is kept.

Each must train AND predict, write every output file and record its network.

    python tests/smoke_train_textguide.py --work /tmp/smoke_textguide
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

RUNS = ("A3_text", "S12_medsiglip")
KEEP = ("--net", "--slg-scales", "--extra-tests", "--seed")
SWAP = {"cls:medsiglip_448": "cls:medsiglip_tiny"}


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def launcher_args(spec: list[str]) -> list[str]:
    """The run's own options from runs.json, minus epochs, batch, folds and GPUs (set by the smoke test)."""
    out, i = [], 0
    while i < len(spec):
        a = spec[i]
        if a in KEEP:
            out += [a, SWAP.get(spec[i + 1], spec[i + 1])]
        i += 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_textguide")
    ap.add_argument("--only", default="", help="comma-separated subset of the two run names")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    common = ["--no-pretrained", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache")]
    for name in RUNS:
        if a.only and name not in a.only.split(","):
            continue
        spec = runs[name]["args"]
        assert runs[name].get("hf_token") is True, name
        own = launcher_args(spec)
        size = f"{H}x{W}" if name == "A3_text" else spec[spec.index("--size") + 1]
        out = root / "results" / name
        rc = run([*common, *own, "--size", size, "--epochs", "2", "--folds", "0,1", "--gpus", "cpu,cpu",
                  "--out", str(out)])
        assert rc == 0, f"{name}: exit code {rc}; see {root / 'work' / name / 'logs'}"
        res = json.loads((out / "metrics.json").read_text())
        assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
        assert "test_ensemble" in res and res["oof"]["n"] == 12
        for k in (0, 1):
            fd = out / "folds" / f"fold{k}"
            meta = json.loads((fd / "fold_meta.json").read_text())
            files = ["oof.csv", "test.csv", "train_curve.csv"]
            files += ["oof_oracle.csv", "oof_deletion.csv"] if name == "A3_text" else []
            for fn in files:
                assert (fd / fn).exists(), fd / fn
            assert own[own.index("--net") + 1] in json.dumps(meta), (name, "net not recorded in fold meta")
        print(f"ok  {name}: 2-fold run trains, predicts and records its network")
    print("all smoke checks of the language-guided runs passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
