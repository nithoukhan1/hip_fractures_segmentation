"""End-to-end smoke test of the loss run (Analysis/38 section 5, Analysis/39) in scripts/train_net.py (CPU, ~5 min).

On the synthetic dataset of tests/synthetic_data.py, without downloads (random weights), it runs the two runs exactly
as named in kaggle/runs.json (A3_lossmc, S10_lossmc), shortened to 2 epochs on 2 folds with their extra tests. Each must
train AND predict, write every output file, and record its option: the consistency and deferred-weight columns of the
training curve (the deferred weights switch on in the last quarter: epoch 2 of 2) and the loss settings in the fold meta.

    python tests/smoke_train_lossmc.py --work /tmp/smoke_lossmc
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

RUNS = ("A3_lossmc", "S10_lossmc")
KEEP = ("--net", "--slg-scales", "--extra-tests", "--seed", "--lossmc")


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def launcher_args(spec: list[str]) -> list[str]:
    """The run's own options from runs.json, minus size, epochs, batch, folds and GPUs (set by the smoke test)."""
    out, i = [], 0
    while i < len(spec):
        a = spec[i]
        flag = a in ("--lossmc",)
        if a in KEEP:
            out += [a] if flag else [a, spec[i + 1]]
        i += 1 if flag else 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_lossmc")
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
            rows = (fd / "train_curve.csv").read_text().splitlines()
            head = rows[0].split(",")
            assert "cons" in head and "drw" in head and "elr" not in head, head
            drw = [float(r.split(",")[head.index("drw")]) for r in rows[1:]]
            assert drw == [0.0, 1.0], drw
            lm = meta["lossmc"]
            assert lm["max_margin"] == 0.5 and lm["beta"] == 0.999 and lm["drw_from_epoch"] == 2, lm
            assert lm["consistency_weight"] == 0.1 and sum(lm["counts"]) > 0 and abs(sum(lm["drw_weights"]) - 6) < 1e-3
        print(f"ok  {name}: 2-fold run trains, predicts and records its option")
    print("all smoke checks of the loss run passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
