"""End-to-end smoke test of the SAM run (Step 64, Analysis/36) in scripts/train_net.py (CPU, a few minutes).

On the synthetic dataset of tests/synthetic_data.py, without downloads (random weights, a tiny random SAM):
  1. trains MaskGeo-Net for 2 epochs on 2 folds (as A3_geometry, shortened) -> fold weights;
  2. runs A3_medsam exactly as named in kaggle/runs.json, but with --trained-weights pointing at those weights,
     the tiny SAM and 1 short decoder epoch.
Checks: no training happens; the MedSAM decoder is fine-tuned and recorded; every output file is written; the
"unrefined" rows of the SAM run are IDENTICAL to the base rows of the trained run (same weights, so the refinement
is the only change); the oracle rows are identical too (the oracle bypasses the refinement).

    python tests/smoke_train_medsam.py --work /tmp/smoke_medsam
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

KEEP = ("--net", "--slg-scales", "--extra-tests", "--seed", "--medsam", "--medsam-epochs")
FLAGS = ("--medsam",)


def run(args_list: list[str]) -> int:
    cmd = [sys.executable, str(REPO / "scripts" / "train_net.py"), *args_list]
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def own_args(spec: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(spec):
        a = spec[i]
        flag = a in FLAGS
        if a in KEEP:
            out += [a] if flag else [a, "1" if a == "--medsam-epochs" else spec[i + 1]]
        i += 1 if flag else 2
    return out


def rows(path: Path) -> dict[str, dict]:
    with open(path, newline="") as fh:
        return {r["file"]: r for r in csv.DictReader(fh)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/smoke_medsam")
    a = ap.parse_args()
    root = Path(a.work).resolve()
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data_root, folds_csv = make_dataset(root, n_per_fold=6, n_test=6)
    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    common = ["--no-pretrained", "--size", f"{H}x{W}", "--batch", "4", "--micro-batch", "2", "--preflight-steps", "2",
              "--data-root", str(data_root), "--folds-csv", str(folds_csv), "--cache-dir", str(root / "cache"),
              "--folds", "0,1", "--gpus", "cpu,cpu"]
    base_out, base_work = root / "results" / "A3_base", root / "work" / "A3_base"
    rc = run([*common, "--net", "slg:convnext_tiny.fb_in22k_ft_in1k:A3", "--slg-scales", "32", "--extra-tests",
              "oracle", "--seed", "2026", "--epochs", "2", "--out", str(base_out), "--work", str(base_work)])
    assert rc == 0, f"training MaskGeo-Net: exit code {rc}"
    spec = runs["A3_medsam"]["args"]
    assert "--trained-weights" in spec and "--medsam" in spec, spec
    out = root / "results" / "A3_medsam"
    rc = run([*common, *own_args(spec), "--trained-weights", str(base_work / "weights"), "--medsam-tiny",
              "--medsam-max-steps", "3", "--epochs", "60", "--out", str(out)])
    assert rc == 0, f"A3_medsam: exit code {rc}"
    res = json.loads((out / "metrics.json").read_text())
    assert res["folds_completed"] == [0, 1] and not res["folds_failed"], res
    for k in (0, 1):
        fd, bd = out / "folds" / f"fold{k}", base_out / "folds" / f"fold{k}"
        meta = json.loads((fd / "fold_meta.json").read_text())
        assert meta["trained_weights"]["file"].endswith(f"fold{k}.pt") and meta["final_loss"] is None, meta
        assert meta["medsam"]["optimizer_steps"] == 3 and meta["medsam"]["femurs"] > 0, meta["medsam"]
        assert (fd / "medsam_curve.csv").exists()
        for fn in ("oof.csv", "test.csv", "oof_unrefined.csv", "oof_oracle.csv", "oof_deletion.csv",
                   "test_unrefined.csv"):
            assert (fd / fn).exists(), fd / fn
        for part in ("oof", "test"):
            un, b0 = rows(fd / f"{part}_unrefined.csv"), rows(bd / f"{part}.csv")
            assert set(un) == set(b0)
            for f in un:
                for c in ("score", "top_cls6", "conf_1", "conf_3"):
                    assert un[f][c] == b0[f][c], (part, f, c, un[f][c], b0[f][c])
            orc, o0 = rows(fd / f"{part}_oracle.csv"), rows(bd / f"{part}_oracle.csv")
            assert all(orc[f]["score"] == o0[f]["score"] for f in orc), part
    print("ok  A3_medsam: loads the trained weights, fine-tunes the MedSAM decoder, refines, and its unrefined and "
          "oracle rows equal the trained run's")
    print("all smoke checks of the SAM run passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
