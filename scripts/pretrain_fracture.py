#!/usr/bin/env python3
"""Fracture pretraining stage of the Fracture-Pretrained ConvNeXt U-Net (Analysis/19; src/femurseg/fracpretrain.py).

Started by scripts/train_net.py --fracture-pretrain grazpedwri before the folds; can also run alone:
    python scripts/pretrain_fracture.py --net m0:convnext_tiny.fb_in22k_ft_in1k --source figshare \
        --data-dir /tmp/grazpedwri --weights /kaggle/working/work/N7/fracture_pretrained.pt \
        --record /kaggle/working/results/N7/pretrain
Writes <record>/prepare_summary.json, pretrain_curve.csv, pretrain_meta.json and the weights.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import fracpretrain as FP  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default="m0:convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--source", default="figshare", help="'figshare' or a folder with the dataset's zip files")
    ap.add_argument("--data-dir", default="/tmp/grazpedwri")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--record", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=FP.threads_default())
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random start instead of ImageNet (tests only)")
    ap.add_argument("--max-steps", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    record = Path(a.record)
    record.mkdir(parents=True, exist_ok=True)
    summary = FP.prepare(a.source, a.data_dir, threads=a.workers, limit=a.limit)
    shutil.copy(Path(a.data_dir) / "prepare_summary.json", record / "prepare_summary.json")
    print("prepared: " + json.dumps({k: summary[k] for k in ("images", "labelled", "split", "findings",
                                                               "fracture_boxes", "prepare_seconds")}), flush=True)
    FP.pretrain(a.net, a.data_dir, a.weights, record, epochs=a.epochs, batch=a.batch, lr=a.lr, workers=a.workers,
                seed=a.seed, device=a.device, amp=not a.no_amp, pretrained=not a.no_pretrained, max_steps=a.max_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
