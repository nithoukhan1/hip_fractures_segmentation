#!/usr/bin/env python3
"""Fracture-Aware Multi-Task YOLO (Analysis/15 section 9), trained and scored exactly like the YOLOv8s-seg baseline.

Same folds, same protocol as `scripts/train_yolo_seg.py` (COCO weights, 100 epochs, batch 8, final weights, no
validation-based choice, threshold fitted on the out-of-fold femurs and applied unchanged to the test set), same
output files. Only the network (`src/femurseg/fracyolo.py`) and the decision rule differ:

  * per-class score q_c = 0.5 * head class probability + 0.5 * highest YOLO confidence of class c;
  * fracture score = 0.5 * head fracture probability + 0.5 * highest YOLO confidence;
  * class = highest q_c; mask = YOLO's highest-confidence instance (class-agnostic);
  * test ensemble: head probabilities and YOLO confidences averaged over the 5 models first, same formulas; mask =
    majority vote of the models that call a fracture themselves.

Columns of the per-case files: the usual ones (conf_1..conf_5 hold q_c, score, top_cls6, Dice ...) plus
box_conf_1..5, head_p, head_h_1..5, yolo_score and yolo_top_cls6. metrics.json also holds two secondary results from
the same run: "head only" and "YOLO only" (each with its own out-of-fold threshold).

    python scripts/train_fracyolo.py --model yolov8s-seg.pt --imgsz 1024 --batch 8 --variant full \
        --out /kaggle/working/results/N3_fracyolo

Variants (ablations, only if the full method passes): full, nohead, noattn, noproto, noaug.

Predict only (no training): --weights-from RUN loads, for each fold, the final weights (last.pt) that an earlier run
of this script saved, found under --weights-root (default /kaggle/input), and writes the same per-case files. Used
when a run trained every fold but stopped before predicting (N3_fracyolo, 2026-12-04: a half-precision error in the
final Ultralytics validation). The weights are searched as <...>/RUN/train/fold<k>/weights/last.pt (the earlier
version's output added as an input), else any fold<k>/weights/last.pt, fold<k>/last.pt or fold<k>.pt whose path names
RUN (also in Kaggle's dataset spelling, lower case with "-"). Exactly one file per fold must match.

    python scripts/train_fracyolo.py --model yolov8s-seg.pt --imgsz 1024 --batch 8 --variant full \
        --weights-from N3_fracyolo --out /kaggle/working/results/N3_fracyolo_predict
"""
from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import train_yolo_seg as base  # noqa: E402
from femurseg import metrics as M  # noqa: E402
from femurseg.data import ImageStore, load_records, read_png  # noqa: E402
from femurseg.evaluation import evaluate, seg_case  # noqa: E402
from femurseg.runner import argv_without, file_md5, git_commit, run_folds  # noqa: E402

MIX = 0.5  # weight of the head (Analysis/15 section 9.2); fixed
EXTRA_COLS = ([f"box_conf_{c}" for c in range(1, 6)] + ["head_p"] + [f"head_h_{c}" for c in range(1, 6)]
              + ["yolo_score", "yolo_top_cls6"])


def write_csv(path: Path, rows: list[dict]) -> None:
    """The usual per-case columns plus this method's own (the shared writer keeps only the usual ones)."""
    import csv
    from femurseg.evaluation import CASE_COLS
    cols = CASE_COLS + EXTRA_COLS
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def read_csv(path: Path) -> list[dict]:
    """The shared reader, plus this method's own columns as numbers (empty = None)."""
    from femurseg.evaluation import read_csv as read_base
    rows = read_base(path)
    for r in rows:
        for c in EXTRA_COLS:
            v = r.get(c)
            r[c] = float(v) if v not in ("", None) else None
    return rows


OWN_FLAGS = {"--variant": "full", "--weights-from": "", "--weights-root": "/kaggle/input"}  # not in the shared parser


def split_own(argv):
    """This script's own flags (OWN_FLAGS, with their defaults) and the rest, for the shared parser."""
    argv = list(sys.argv[1:] if argv is None else argv)
    own = dict(OWN_FLAGS)
    for flag in OWN_FLAGS:
        for i, a in enumerate(argv):
            if a == flag and i + 1 < len(argv):
                own[flag] = argv[i + 1]
                del argv[i:i + 2]
                break
            if a.startswith(flag + "="):
                own[flag] = a.split("=", 1)[1]
                del argv[i]
                break
    return own, argv


def split_variant(argv):
    own, rest = split_own(argv)
    return own["--variant"], rest


def parse_args(argv=None):
    own, rest = split_own(argv)
    from femurseg.fracyolo import modules_on
    modules_on(own["--variant"])  # raises on an unknown variant
    args = base.parse_args(rest)
    args.variant = own["--variant"]
    args.weights_from = own["--weights-from"]
    args.weights_root = Path(own["--weights-root"])
    return args


def find_fold_weights(root: Path, run: str, k: int) -> Path:
    """The saved final weights of fold k of the earlier run ``run`` under ``root`` (see the module docstring)."""
    exact = sorted(p for p in root.rglob(f"{run}/train/fold{k}/weights/last.pt"))
    if not exact:
        slug = run.lower().replace("_", "-")
        cands = [*root.rglob(f"fold{k}/weights/last.pt"), *root.rglob(f"fold{k}/last.pt"), *root.rglob(f"fold{k}.pt")]
        exact = sorted({p for p in cands if any(q == run or q.lower().replace("_", "-") == slug for q in p.parts)})
    if len(exact) != 1:
        raise FileNotFoundError(f"weights of fold {k} of run {run} under {root}: expected exactly one file, found "
                                f"{len(exact)}: {[str(p) for p in exact][:5]}. Add the output of the run's Kaggle "
                                f"version (or a dataset made from work/{run}/train/fold*/weights/last.pt) as an input.")
    return exact[0]


# ------------------------------------------------------------------------------------------- decision rule


def combine(box_conf, head_p, head_h):
    """box_conf (5,), head_p scalar or None, head_h (5,) or None -> (q (5,), score, top_cls6)."""
    box_conf = np.asarray(box_conf, float)
    if head_p is None:  # no head (ablation without modules 1 and 2): the article's rule
        q, score = box_conf, float(box_conf.max())
    else:
        q = MIX * np.asarray(head_h, float) + (1 - MIX) * box_conf
        score = MIX * float(head_p) + (1 - MIX) * float(box_conf.max())
    return q, score, int(np.argmax(q)) + 1


# ------------------------------------------------------------------------------------------------ one fold


def run_fold(args) -> None:
    k, device = args.fold, args.device
    t0 = time.time()
    fold_out = args.out / "folds" / f"fold{k}"
    fold_out.mkdir(parents=True, exist_ok=True)
    recs, train, held, test = base.fold_records(args, k)
    store = ImageStore(args.data_root, recs)
    yaml = base.export_yolo_fold(store, train, held, args.work / "yolo_data" / f"fold{k}")
    print(f"[fold {k}] variant {args.variant}: {len(train)} training femurs, {len(held)} held out, {len(test)} test",
          flush=True)

    import torch
    from ultralytics import YOLO, __version__ as ul_version, settings
    from femurseg.fracyolo import make_trainer, modules_on

    if settings.get("sync"):
        settings.update({"sync": False})
    extra = json.loads(args.extra_train)
    if modules_on(args.variant)["proto"]:
        extra.setdefault("mask_ratio", 2)  # outlines rasterised at 1/2 resolution, like the finer prototypes
    cache = {"ram": "ram", "disk": "disk", "none": False}[args.cache]
    if args.weights_from:  # predict only: the final weights of an earlier run of this script
        last = find_fold_weights(args.weights_root, args.weights_from, k)
        save_dir = last.parent.parent if last.parent.name == "weights" else last.parent
        print(f"[fold {k}] predict only, weights {last} (md5 {file_md5(str(last))})", flush=True)
    else:
        model = YOLO(args.model)
        model.train(data=str(yaml), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=device,
                    workers=args.workers, seed=args.seed, deterministic=True, cache=cache, val=False, plots=False,
                    project=str(args.work / "train"), name=f"fold{k}", exist_ok=True,
                    trainer=make_trainer(args.variant), **extra)
        save_dir = Path(model.trainer.save_dir)
        last = save_dir / "weights" / "last.pt"
    t_train = time.time() - t0
    for name, dst in (("results.csv", "train_curve.csv"), ("args.yaml", "ultralytics_args.yaml")):
        if (save_dir / name).exists():
            shutil.copy2(save_dir / name, fold_out / dst)

    model = YOLO(str(last))
    mask_dir = args.work / "pred_masks"
    parts = [("oof", held)] + ([] if args.no_test else [("test", test)])
    for part, rs in parts:
        rows = predict_cases(model, store, rs, args, device, k, mask_dir / part / f"fold{k}")
        write_csv(fold_out / f"{part}.csv", rows)
    meta = {"fold": k, "device": device, "variant": args.variant,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_train": len(train), "n_held_out": len(held), "n_test": 0 if args.no_test else len(test),
            "train_minutes": round(t_train / 60, 2), "total_minutes": round((time.time() - t0) / 60, 2),
            "weights": str(last), "weights_md5": file_md5(str(last)), "predict_only": bool(args.weights_from),
            "weights_from": args.weights_from or None, "ultralytics": ul_version, "torch": torch.__version__,
            "python": platform.python_version(),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None}
    (fold_out / "fold_meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(args.work / "yolo_data" / f"fold{k}", ignore_errors=True)
    print(f"[fold {k}] done in {meta['total_minutes']} min", flush=True)


def predict_cases(model, store, recs, args, device, k, mask_dir: Path) -> list[dict]:
    """Like the YOLO baseline, plus the head's probabilities and the decision rule of Analysis/15 section 9.2."""
    import cv2

    mask_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r_i in range(0, len(recs), 16):
        chunk = {r.file: r for r in recs[r_i:r_i + 16]}
        results = model.predict(source=[str(store.path(r, "image")) for r in chunk.values()], imgsz=args.imgsz,
                                conf=args.conf_min, iou=0.7, max_det=args.max_det, retina_masks=True,
                                device=device, verbose=False, stream=True)
        last_out, j = None, 0
        for res in results:
            # Ultralytics may batch several images in one forward pass: the head's outputs of that pass are read in
            # the order of the results (a new pass = a new output object).
            net = model.predictor.model.model
            head = net.head_outputs() if getattr(net, "frac_head", None) is not None else None
            if head is not None:
                if net._frac_out is not last_out:
                    last_out, j = net._frac_out, 0
                else:
                    j += 1
                if j >= len(head[0]):
                    raise RuntimeError("head outputs out of step with the results")
            head_p = float(head[0][j]) if head is not None else None
            head_h = head[1][j].cpu().numpy() if head is not None else None
            rec = chunk[Path(res.path).name]
            gt = store.mask(rec) > 0
            n = 0 if res.boxes is None else len(res.boxes)
            conf = res.boxes.conf.cpu().numpy() if n else np.zeros(0)
            cls = res.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
            masks = (res.masks.data.cpu().numpy() > 0.5) if (n and res.masks is not None) else np.zeros((0,) + gt.shape, bool)
            if masks.shape[1:] != gt.shape:
                masks = np.stack([cv2.resize(m.astype(np.uint8), gt.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                                  for m in masks]) if len(masks) else np.zeros((0,) + gt.shape, bool)
            box = np.array([float(conf[cls == c].max()) if (cls == c).any() else 0.0 for c in range(5)])
            q, score, top = combine(box, head_p, head_h)
            row = {"file": rec.file, "split": rec.split, "fold": rec.fold, "model": k, "cls6_true": rec.cls6, "n_det": n}
            row.update({f"conf_{c + 1}": round(float(q[c]), 6) for c in range(5)})
            row.update({f"box_conf_{c + 1}": round(float(box[c]), 6) for c in range(5)})
            row["head_p"] = round(head_p, 6) if head_p is not None else ""
            row.update({f"head_h_{c + 1}": (round(float(head_h[c]), 6) if head_h is not None else "") for c in range(5)})
            row["score"], row["top_cls6"], row["top_conf"] = round(score, 6), top, round(score, 6)
            row["yolo_score"] = round(float(box.max()), 6)
            row["yolo_top_cls6"] = int(cls[int(np.argmax(conf))]) + 1 if n else 0
            top_mask = np.zeros_like(gt)
            if n:
                top_mask = masks[int(np.argmax(conf))]
                cv2.imwrite(str(mask_dir / rec.file), top_mask.astype(np.uint8) * 255)
            union = masks[conf >= base.DEFAULT_TAU].any(axis=0) if n else np.zeros_like(gt)
            row["area_gt"], row["area_top"], row["area_union025"] = int(gt.sum()), int(top_mask.sum()), int(union.sum())
            if gt.any():
                row.update(seg_case(top_mask, gt), dice_union025=round(M.dice(union, gt), 6))
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- ensemble


def ensemble_rows(test_by_model, store, recs_by_file, mask_root: Path, tau: float) -> list[dict]:
    models = sorted(test_by_model)
    files = [r["file"] for r in test_by_model[models[0]]]
    by = {m: {r["file"]: r for r in test_by_model[m]} for m in models}
    rows = []
    for f in files:
        rs = [by[m][f] for m in models]
        box = np.array([[r[f"box_conf_{c}"] for c in range(1, 6)] for r in rs], float).mean(0)
        has_head = rs[0].get("head_p") is not None
        head_p = float(np.mean([r["head_p"] for r in rs])) if has_head else None
        head_h = np.array([[r[f"head_h_{c}"] for c in range(1, 6)] for r in rs], float).mean(0) if has_head else None
        q, score, top = combine(box, head_p, head_h)
        row = {"file": f, "split": "test", "fold": -1, "model": "ensemble", "cls6_true": rs[0]["cls6_true"],
               "n_det": float(np.mean([r["n_det"] for r in rs])), "score": score, "top_cls6": top, "top_conf": score}
        row.update({f"conf_{c + 1}": float(q[c]) for c in range(5)})
        row.update({f"box_conf_{c + 1}": float(box[c]) for c in range(5)})
        row["head_p"] = head_p if has_head else ""
        row.update({f"head_h_{c + 1}": (float(head_h[c]) if has_head else "") for c in range(5)})
        row["yolo_score"] = float(box.max())
        row["yolo_top_cls6"] = int(np.argmax(box)) + 1 if box.max() > 0 else 0
        rec = recs_by_file[f]
        gt = store.mask(rec) > 0
        votes, n_vote = np.zeros(gt.shape, np.float32), 0
        if score >= tau:
            for m, r in zip(models, rs):
                p = mask_root / f"fold{m}" / f
                if r["score"] >= tau and p.exists():
                    votes += read_png(p) > 0
                    n_vote += 1
        ens_mask = votes >= max(n_vote, 1) / 2
        row["area_gt"], row["area_top"] = int(gt.sum()), int(ens_mask.sum())
        if gt.any():
            row.update(seg_case(ens_mask, gt, nd=None))
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------- secondary results


def as_rule(rows, rule: str) -> list[dict]:
    """Rows re-scored by one secondary rule: 'head' (head only) or 'yolo' (the article's rule on this network)."""
    out = []
    for r in rows:
        r2 = dict(r)
        if rule == "head":
            if r.get("head_p") is None:
                return []
            h = [float(r[f"head_h_{c}"]) for c in range(1, 6)]
            r2["score"], r2["top_cls6"] = float(r["head_p"]), int(np.argmax(h)) + 1
        else:
            r2["score"], r2["top_cls6"] = float(r["yolo_score"]), int(r["yolo_top_cls6"])
        out.append(r2)
    return out


def secondary(args, res: dict) -> dict:
    oof = read_csv(args.out / "per_case_oof.csv")
    ens_path = args.out / "per_case_test_ensemble.csv"
    ens = read_csv(ens_path) if ens_path.exists() else []
    out = {}
    for rule in ("head", "yolo"):
        o = as_rule(oof, rule)
        if not o:
            continue
        tau = M.youden_threshold([r["cls6_true"] > 0 for r in o], [r["score"] for r in o])
        block = {"threshold": tau, "oof": {k: v for k, v in evaluate(o, tau).items() if isinstance(v, (int, float))}}
        if ens:
            e = as_rule(ens, rule)
            block["test_ensemble_scores_only"] = {k: v for k, v in evaluate(e, tau).items()
                                                  if isinstance(v, (int, float)) and "dice" not in k and "iou" not in k}
        out[{"head": "head_only", "yolo": "yolo_only"}[rule]] = block
    return out


# -------------------------------------------------------------------------------------------- controller


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker:
        run_fold(args)
        return 0
    base.ensemble_rows = ensemble_rows  # base.aggregate builds the test ensemble with this rule
    base.read_csv, base.write_csv = read_csv, write_csv  # and keeps this method's columns
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    n_par = max(1, len(args.gpu_list))
    if args.workers <= 0:
        import os
        args.workers = max(1, min(8, (os.cpu_count() or 2) // n_par))
    git = git_commit(REPO)
    weights = args.model if args.export_only else base.prepare_ultralytics(args.model, args.work / "start_weights")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(git_commit=git, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  start_weights=weights, start_weights_md5=file_md5(weights), method="Fracture-Aware Multi-Task YOLO",
                  protocol="final weights (last.pt), val=False during training, threshold fitted on OOF (Youden); "
                           "decision rule Analysis/15 section 9.2")
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    if args.export_only:
        for k in args.fold_list:
            recs, train, held, _ = base.fold_records(args, k)
            y = base.export_yolo_fold(ImageStore(args.data_root, recs), train, held, args.work / "yolo_data" / f"fold{k}")
            print(f"fold {k}: {len(train)} train, {len(held)} val -> {y}")
        return 0

    worker_args = [*argv_without(argv), "--model", weights, "--workers", str(args.workers)]
    done, skipped, failed = run_folds(Path(__file__).resolve(), worker_args, args.fold_list, args.gpu_list, args.out,
                                      args.work, t0, args.time_budget_h, args.est_fold_min)
    res = base.aggregate(args, done, skipped, failed, t0)
    if res.get("oof"):
        res["secondary"] = secondary(args, res)
    (args.out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    if res.get("oof"):
        base.write_summary(args, res)
        s = res["secondary"]
        lines = ["", "## Secondary results from the same run (not the decision rule)", "",
                 "| Rule | OOF accuracy | OOF macro-F1 | OOF AUC | Test ensemble accuracy | Test ensemble macro-F1 |",
                 "|---|---|---|---|---|---|"]
        for key, label in (("head_only", "Head only"), ("yolo_only", "YOLO only (the article's rule)")):
            if key in s:
                o, t = s[key]["oof"], s[key].get("test_ensemble_scores_only", {})
                lines.append(f"| {label} | {o['accuracy_6class']:.3f} | {o['macro_f1']:.3f} | {o['auc_fracture']:.3f} | "
                             f"{t.get('accuracy_6class', float('nan')):.3f} | {t.get('macro_f1', float('nan')):.3f} |")
        with open(args.out / "summary.md", "a") as fh:
            fh.write("\n".join(lines) + "\n")
        print((args.out / "summary.md").read_text())
    print(f"folds done {sorted(done)}, skipped {sorted(skipped)}, failed {sorted(failed)}; "
          f"total {(time.time() - t0) / 60:.1f} min")
    return 0 if not failed and not skipped else (1 if failed else 3)


if __name__ == "__main__":
    sys.exit(main())
