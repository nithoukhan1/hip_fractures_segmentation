#!/usr/bin/env python3
"""PENGWIN X-ray headroom run (Step 78, Analysis/48 section 5): where does the current best approach lose?

Two parts, both on fold 0 of splits/pengwin_folds_v1.csv (20 of the 100 training CTs held out, grouped by CT):

1. Representation ceiling (CPU, no training). The best challenge entries (SMILE, MedIG) encode each bone as a
   primary fragment plus the rest. Here the ground truth itself is put through that encoding (largest fragment +
   union of the others, then connected components) and scored against the true fragments. Whatever it loses is
   lost by ANY network that uses this encoding: fragments that touch or overlap fuse.
2. One trained model of that family: a ConvNeXt-Tiny U-Net (our hip backbone) with six sigmoid channels (primary
   and secondary for sacrum, left and right hip bone), then the same decoding. Scored with the challenge-style
   fragment IoU and the four headroom numbers: recall inside against outside overlapping pixels, IoU by fragment
   size, false fragments per image, fused fragments per image.

Outputs in --out: label_stats.json, ceiling.json, metrics.json, per_image.csv, train_log.csv, summary.md.
Weights in --work (default /kaggle/working/work/<run>/fold0.pt).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from pengwin import data as D  # noqa: E402
from pengwin import metrics as PM  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="/kaggle/input/datasets/anaklusm0s/xray-pengwin")
    ap.add_argument("--folds", default=str(D.DEFAULT_FOLDS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--encoder", default="convnext_tiny")
    ap.add_argument("--model", default="unet6", choices=["unet6", "querynet"],
                    help="unet6: primary + secondary U-Net (the baseline family); querynet: Fragment Query Network")
    ap.add_argument("--anatomy-mask", type=int, default=1, help="querynet: slots look only inside their bone")
    ap.add_argument("--anatomy-queries", type=int, default=1, help="querynet: slots carry their bone's embedding")
    ap.add_argument("--line-head", type=int, default=1, help="querynet: train the fracture-line map")
    ap.add_argument("--score-thr", type=float, default=0.5, help="querynet: keep slots with this score or more")
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epoch-images", type=int, default=4000,
                    help="training views per epoch, drawn at random (seeded); 0 = every training view once per epoch")
    ap.add_argument("--deterministic", type=int, default=1, help="deterministic cuDNN kernels (repeatable runs)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-views", type=int, default=25, help="evenly spaced views per held-out CT for the model")
    ap.add_argument("--ceiling-views", type=int, default=100, help="views per held-out CT for the ceiling check")
    ap.add_argument("--min-area", type=int, default=100, help="smallest predicted fragment kept (pixels)")
    ap.add_argument("--also-min-areas", default="", help="extra smallest-fragment sizes to report, e.g. 30,300 "
                    "(reported only; the main result keeps --min-area)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--gpus", default="")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-cts", type=int, default=0, help="smoke tests only: use this many CTs")
    ap.add_argument("--skip-train", action="store_true", help="ceiling check only")
    ap.add_argument("--work", default="")
    ap.add_argument("--resume", default="", help="checkpoint to continue from; 'auto' looks for <run>_checkpoint.pt "
                    "under --resume-root (the output of an earlier Kaggle version, attached as input)")
    ap.add_argument("--resume-root", default="/kaggle/input")
    ap.add_argument("--epochs-per-process", type=int, default=0,
                    help="train this many epochs in a fresh child process, then start the next child from the "
                         "checkpoint (in the same session), so memory cannot build up over a long run; 0 = one process")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="pause (checkpoint saved) at the end of an epoch when less RAM than this is free")
    ap.add_argument("--time-limit-min", type=float, default=0,
                    help="stop starting epochs when the next one would end after this many minutes of the session "
                         "(checkpoint saved, run paused); 0 = no limit")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


# ---------------------------------------------------------------- part 1: label statistics and ceiling
def _ceiling_one(item):
    key, (ip, lp), min_area = item
    seg = D.read_tif(lp)
    gt = D.decode_label(seg)
    ov = D.overlap_map(seg)
    t = D.targets_from_label(gt, seg.shape)
    pr = PM.fragments_from_channels(t.astype(np.float32), thr=0.5, min_area=min_area)
    rec = PM.image_metrics(gt, pr, ov)
    stats = {"n": {b: len(gt[b]) for b in D.BONES},
             "largest_is_id1": [int(np.argmax([m.sum() for _, m in gt[b]]) == 0) for b in D.BONES if gt[b]],
             "overlap_px": int(ov.sum()), "bone_px": int((seg > 0).sum())}
    return key, rec, stats


def ceiling(pairs, keys, min_area, workers):
    items = [(k, pairs[k], min_area) for k in keys]
    with Pool(max(1, workers)) as pool:
        res = pool.map(_ceiling_one, items, chunksize=8)
    recs = [r for _, r, _ in res]
    st = [s for _, _, s in res]
    frag_counts = [sum(s["n"].values()) for s in st]
    lab = {
        "images": len(st),
        "fragments_per_image": {"mean": float(np.mean(frag_counts)), "median": float(np.median(frag_counts)),
                                "max": int(np.max(frag_counts))},
        "fragments_per_bone_mean": {b: float(np.mean([s["n"][b] for s in st])) for b in D.BONES},
        "images_with_secondary_fragments": float(np.mean([any(v > 1 for v in s["n"].values()) for s in st])),
        "largest_fragment_has_id_1": float(np.mean([x for s in st for x in s["largest_is_id1"]])),
        "overlap_share_of_bone_pixels": float(sum(s["overlap_px"] for s in st) / max(sum(s["bone_px"] for s in st), 1)),
    }
    return PM.summarise(recs), lab, {k: r for (k, r, _) in res}


# ---------------------------------------------------------------- part 2: model
def build_model(encoder: str, pretrained: bool, a=None):
    import segmentation_models_pytorch as smp

    if a is not None and a.model == "querynet":
        from pengwin.querynet import FragmentQueryNet

        return FragmentQueryNet(encoder, pretrained, anatomy_mask=bool(a.anatomy_mask),
                                anatomy_queries=bool(a.anatomy_queries))

    return smp.Unet(encoder_name=f"tu-{encoder}", encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=6)


def gpu_augment(x, t, gen=None):
    """Random flip (left and right hip channels swapped), rotation +-10 deg, scale 0.9-1.1, shift +-5%."""
    import torch
    import torch.nn.functional as F

    n = x.shape[0]
    dev = x.device
    shape5 = t.shape if t.dim() == 5 else None  # (N, 3 bones, 10 fragments, H, W) for the Fragment Query Network
    if shape5 is not None:
        t = t.flatten(1, 2)
    perm = [0, 1, 4, 5, 2, 3] if shape5 is None else [*range(10), *range(20, 30), *range(10, 20)]
    flip = torch.rand(n, device=dev, generator=gen) < 0.5
    if flip.any():
        x[flip] = x[flip].flip(-1)
        tf = t[flip].flip(-1)
        t[flip] = tf[:, perm]
    ang = (torch.rand(n, device=dev, generator=gen) * 20 - 10) * math.pi / 180
    sc = torch.rand(n, device=dev, generator=gen) * 0.2 + 0.9
    tx = torch.rand(n, device=dev, generator=gen) * 0.1 - 0.05
    ty = torch.rand(n, device=dev, generator=gen) * 0.1 - 0.05
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = torch.cos(ang) / sc, -torch.sin(ang) / sc
    theta[:, 1, 0], theta[:, 1, 1] = torch.sin(ang) / sc, torch.cos(ang) / sc
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    t = F.grid_sample(t, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return x, (t if shape5 is None else t.view(shape5))


def to_input(x):
    """(N, 1, H, W) in [0, 1] -> 3 ImageNet-normalised channels."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x.repeat(1, 3, 1, 1) - mean) / std


def seg_loss(logits, t):
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, t)
    p = logits.sigmoid()
    inter = (p * t).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + t.sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + dice.mean()


def collate(batch):
    import torch

    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    t = torch.from_numpy(np.stack([b[1] for b in batch]))
    return x, t, [b[2] for b in batch]


def _limit_malloc(_worker_id=None):
    """Return large freed arrays to the system at once (glibc otherwise raises its mmap threshold and keeps them,
    so a long run's memory can creep up). Used in the main process and in every data-loader worker."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD = 1 MB, fixed
    except Exception:
        pass


def _trim_malloc():
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def mem_status() -> tuple[str, float]:
    """('RAM ...' text for the log, free GB that cannot be taken back by the system).

    Step 81 counted the file cache (the X-rays read from disk, which the system frees by itself) as used, so both
    runs paused for nothing. Now "used" = anonymous + shared memory of the container (cgroup memory.stat), and the
    training process and its data-loader workers are reported by PSS (shared pages counted once)."""
    def rd(p):
        try:
            return open(p).read().strip()
        except OSError:
            return ""
    g = 2 ** 30
    info = {ln.split(":")[0]: int(ln.split()[1]) * 1024 for ln in rd("/proc/meminfo").splitlines() if ln.split()[1:]}
    total = info.get("MemTotal", 0)
    used = total - info.get("MemAvailable", 0)
    stat = dict(ln.split() for ln in rd("/sys/fs/cgroup/memory.stat").splitlines() if len(ln.split()) == 2)
    mx = rd("/sys/fs/cgroup/memory.max")
    if mx.isdigit() and "anon" in stat:
        total, used = int(mx), int(stat["anon"]) + int(stat.get("shmem", 0))
    main_pss = work_pss = 0
    me = str(os.getpid())
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        st = rd(f"/proc/{pid}/stat").rsplit(")", 1)[-1].split()
        if not st or not (pid == me or st[1] == me):
            continue
        pss = sum(int(ln.split()[1]) * 1024 for ln in rd(f"/proc/{pid}/smaps_rollup").splitlines()
                  if ln.startswith("Pss:"))
        if pid == me:
            main_pss = pss
        else:
            work_pss += pss
    free = total - used
    return (f"RAM in use {used / g:.1f} of {total / g:.1f} GB (file cache not counted); training process "
            f"{main_pss / g:.1f} GB, data-loader workers {work_pss / g:.1f} GB"), free / g


CKPT_KEYS = ("encoder", "fold", "epochs", "epoch_images", "batch", "lr", "weight_decay", "seed", "pretrained", "model",
             "anatomy_mask", "anatomy_queries", "line_head")


def find_checkpoint(a, run: str) -> Path | None:
    """The checkpoint of this run with the most finished epochs below --resume-root (or the file --resume names)."""
    if a.resume and a.resume != "auto":
        return Path(a.resume)
    best, best_ep = None, -1
    for d, dirs, files in os.walk(a.resume_root):
        skip = os.path.realpath(a.data_root)  # do not walk the 100,000 dataset files
        dirs[:] = [x for x in dirs if x != "images" and os.path.realpath(os.path.join(d, x)) != skip]
        if f"{run}_checkpoint.json" in files and f"{run}_checkpoint.pt" in files:
            ep = json.loads((Path(d) / f"{run}_checkpoint.json").read_text()).get("epochs_done", -1)
            if ep > best_ep:
                best, best_ep = Path(d) / f"{run}_checkpoint.pt", ep
    return best


def train_and_predict(a, pairs, train_keys, val_keys, out: Path, work: Path):
    import torch
    from torch.utils.data import DataLoader

    if a.gpus:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpus)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if a.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.encoder, bool(a.pretrained), a).to(dev)
    query = a.model == "querynet"
    if query:
        from pengwin.querynet import query_loss
    if dev.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    ds = D.PengwinDataset(pairs, train_keys, train=True, seed=a.seed, target="fragments" if query else "six")
    sampler = D.EpochSampler(len(ds), a.epoch_images, a.seed)  # the same order and augmentation on every run
    dl = DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                    pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=False,
                    worker_init_fn=_limit_malloc)  # fresh workers every epoch: their memory cannot build up
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    per_epoch = len(sampler)
    steps = a.epochs * (per_epoch // a.batch)
    print(f"{per_epoch} training views per epoch, {a.epochs} epochs, {steps} optimiser steps", flush=True)
    warm = max(1, steps // a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    log, start = [], 0
    run = out.name
    work.mkdir(parents=True, exist_ok=True)
    ck = find_checkpoint(a, run) if a.resume else None
    if a.resume and ck is None:
        print(f"RESUME: no {run}_checkpoint.pt found under {a.resume_root}; starting from epoch 1", flush=True)
    if ck is not None:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        diff = {k: (c["config"].get(k), getattr(a, k)) for k in CKPT_KEYS if c["config"].get(k) != getattr(a, k)}
        if diff:
            raise SystemExit(f"RESUME REFUSED: {ck} was trained with other settings {diff}")
        (model.module if hasattr(model, "module") else model).load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        torch.set_rng_state(c["rng_cpu"])
        if dev.type == "cuda" and c.get("rng_cuda"):
            torch.cuda.set_rng_state_all(c["rng_cuda"][: torch.cuda.device_count()])
        start, log = c["epochs_done"], c["log"]
        sampler.epoch = start
        print(f"RESUMED from {ck}: {start} of {a.epochs} epochs done", flush=True)
    done_before = log[-1]["minutes"] if log else 0.0
    t0 = time.time()
    paused = False
    chunk_end = False
    for ep in range(start, a.epochs):
        if a.child and a.epochs_per_process and ep - start >= a.epochs_per_process:
            chunk_end = True  # this child's share is done; the parent starts the next one from the checkpoint
            break
        if a.time_limit_min and log:  # would the next epoch end after the session's limit?
            per_ep = (log[-1]["minutes"] - (log[-2]["minutes"] if len(log) > 1 else 0)) * 60
            if (time.time() - a.t_start + 1.1 * per_ep) / 60 > a.time_limit_min:
                paused = True
                break
        model.train()
        tot, nb, te = 0.0, 0, time.time()
        gen = torch.Generator(device=dev)
        gen.manual_seed(a.seed * 1_000_003 + ep)  # GPU augmentation fixed by (seed, epoch), also after a resume
        for x, t, _ in dl:
            x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True).float()
            x, t = gpu_augment(x, t, gen)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                if query:
                    loss, _ = query_loss(model(to_input(x)), t, line_head=bool(a.line_head))
                else:
                    loss = seg_loss(model(to_input(x)).float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
            if nb % 500 == 0:
                print(f"  epoch {ep + 1} batch {nb}: loss {tot / nb:.4f}; {mem_status()[0]}", flush=True)
        ips = nb * a.batch / (time.time() - te)
        log.append({"epoch": ep + 1, "loss": tot / max(nb, 1), "images_per_s": round(ips, 1),
                    "minutes": round(done_before + (time.time() - t0) / 60, 2)})
        eta = (time.time() - t0) / (ep + 1 - start) * (a.epochs - ep - 1) / 60
        if True:  # a checkpoint after every epoch, so a stop or a kill loses at most one epoch
            torch.save({"config": {k: getattr(a, k) for k in CKPT_KEYS}, "epochs_done": ep + 1, "log": log,
                        "model": (model.module if hasattr(model, "module") else model).state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "rng_cpu": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None},
                       work / f"{run}_checkpoint.pt.tmp")
            os.replace(work / f"{run}_checkpoint.pt.tmp", work / f"{run}_checkpoint.pt")
            (work / f"{run}_checkpoint.json").write_text(json.dumps({"epochs_done": ep + 1, "of": a.epochs}))
        _trim_malloc()
        mtxt, mfree = mem_status()
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / max(nb, 1):.4f} {ips:.1f} img/s, about {eta:.0f} min left; {mtxt}",
              flush=True)
        if a.min_free_gb and mfree < a.min_free_gb and ep + 1 < a.epochs:
            print(f"LOW MEMORY ({mfree:.1f} GB free < {a.min_free_gb} GB): pausing with the checkpoint saved", flush=True)
            paused = True
            break
    with open(out / "train_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    if chunk_end:
        return "chunk", log
    if paused:
        return None, log
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save(state, work / f"fold{a.fold}.pt")

    # prediction of the held-out views
    model.eval()
    vds = D.PengwinDataset(pairs, val_keys, train=False)
    vdl = DataLoader(vds, batch_size=a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate)
    probs = {}
    with torch.no_grad():
        for x, _, keys in vdl:
            x = x.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                o = model(to_input(x))
                if query:
                    from pengwin.querynet import candidates
                    for k, mk, sk in zip(keys, o["masks"].float().sigmoid().cpu().numpy(),
                                         o["scores"].float().sigmoid().cpu().numpy()):
                        probs[k] = candidates(mk, sk, a.score_thr)
                    continue
                p = o.float().sigmoid().cpu().numpy()
            for k, pk in zip(keys, p):
                probs[k] = (pk * 255).round().astype(np.uint8)
    return probs, log


def _score_one(item):
    key, lp, prob, min_area = item
    seg = D.read_tif(lp)
    gt = D.decode_label(seg)
    if isinstance(prob, dict):  # Fragment Query Network: kept slots
        from pengwin.querynet import fragments_from_candidates
        pr = fragments_from_candidates(prob, seg.shape, min_area=min_area)
    else:
        pr = PM.fragments_from_channels(prob.astype(np.float32) / 255.0, thr=0.5, min_area=min_area)
    return key, PM.image_metrics(gt, pr, D.overlap_map(seg))


CHUNK_EXIT = 75


def run_children(a, argv, out: Path, work: Path) -> int:
    """Train in fresh child processes of --epochs-per-process epochs each, all within this session."""
    import subprocess

    base = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ, PENGWIN_SESSION_START=str(a.t_start))
    ck = work / f"{out.name}_checkpoint.pt"
    n = 0
    while True:
        n += 1
        extra = ["--resume", str(ck)] if ck.exists() else []  # own checkpoint of this session, else as asked
        print(f"---- training process {n} (epochs in steps of {a.epochs_per_process})", flush=True)
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *base, "--child", *extra], env=env).returncode
        if rc != CHUNK_EXIT:
            return rc


def main(argv=None) -> int:
    a = parse(argv)
    a.t_start = float(os.environ.get("PENGWIN_SESSION_START", time.time()))  # the session's start, also in a child
    _limit_malloc()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work) if a.work else out.parent.parent / "work" / out.name
    pairs = D.find_pairs(a.data_root)
    if a.max_cts:
        keep = sorted({k[:3] for k in pairs})[: a.max_cts]
        pairs = {k: v for k, v in pairs.items() if k[:3] in keep}
    if not pairs:
        print(f"NO DATASET FOUND under {a.data_root}: no train/.../input and output .tif pairs", flush=True)
        return 3
    folds = D.read_folds(a.folds)
    if a.max_cts:  # smoke tests: put the first CT in the held-out fold
        cts = sorted({k[:3] for k in pairs})
        folds = {c: (a.fold if i == 0 else (a.fold + 1) % 5) for i, c in enumerate(cts)}
    train_keys, val_all = D.split_keys(pairs, folds, a.fold)
    print(f"{len(pairs)} image/label pairs; training {len(train_keys)} views of "
          f"{len({k[:3] for k in train_keys})} CTs; held out {len(val_all)} views of {len({k[:3] for k in val_all})} CTs",
          flush=True)

    t0 = time.time()
    if a.child and (out / "ceiling.json").exists():  # the parent did the ceiling check
        ceil, lab = json.loads((out / "ceiling.json").read_text()), json.loads((out / "label_stats.json").read_text())
    else:
        ceil_keys = D.pick_views(val_all, a.ceiling_views)
        ceil, lab, _ = ceiling(pairs, ceil_keys, min_area=0, workers=a.workers)
        (out / "label_stats.json").write_text(json.dumps(lab, indent=2))
        (out / "ceiling.json").write_text(json.dumps(ceil, indent=2))
        print(f"ceiling check on {len(ceil_keys)} views: fragment IoU {ceil['fragment_iou_image_mean']:.4f}, fused "
              f"{ceil['fused_fragments_per_image']:.3f} per image ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if a.epochs_per_process and not a.child and not a.skip_train:
        return run_children(a, argv, out, work)

    res = {"run": out.name, "fold": a.fold, "encoder": a.encoder, "network": a.model, "epochs": a.epochs, "epoch_images": a.epoch_images,
           "representation_ceiling": ceil, "label_stats": lab}
    if not a.skip_train:
        val_keys = D.pick_views(val_all, a.val_views)
        probs, log = train_and_predict(a, pairs, train_keys, val_keys, out, work)
        if isinstance(probs, str):
            return CHUNK_EXIT
        if probs is None:
            done = log[-1]["epoch"]
            res["paused"] = {"epochs_done": done, "of": a.epochs, "checkpoint": str(work / f"{out.name}_checkpoint.pt")}
            (out / "metrics.json").write_text(json.dumps(res, indent=2))
            msg = (f"PAUSED after epoch {done} of {a.epochs} (time or memory limit). The checkpoint is "
                   f"in this version's output. To continue: attach this version's output as input (Add Input -> "
                   f"Notebook Output) and Save Version again with the same RUN.")
            (out / "summary.md").write_text(f"# {out.name}: paused\n\n{msg}\n")
            print("=" * 100 + "\n" + msg + "\n" + "=" * 100, flush=True)
            return 0
        items = [(k, pairs[k][1], probs[k], a.min_area) for k in val_keys]
        with Pool(max(1, a.workers)) as pool:
            scored = pool.map(_score_one, items, chunksize=4)
        recs = [r for _, r in scored]
        res["model"] = PM.summarise(recs)
        extra = [int(v) for v in a.also_min_areas.split(",") if v.strip()]
        if extra:
            res["model_other_min_areas"] = {}
            for ma in extra:
                items = [(k, pairs[k][1], probs[k], ma) for k in val_keys]
                with Pool(max(1, a.workers)) as pool:
                    res["model_other_min_areas"][str(ma)] = PM.summarise([r for _, r in pool.map(_score_one, items, chunksize=4)])
        res["model"]["training_minutes"] = log[-1]["minutes"]
        res["model"]["images_per_s"] = log[-1]["images_per_s"]
        with open(out / "per_image.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["key", "gt_fragments", "fragment_iou", "false_fragments", "fused", "anatomy_iou"])
            for k, r in scored:
                w.writerow([k, r["n_gt"], round(float(np.mean(r["frag_ious"])), 4) if r["frag_ious"] else "",
                            r["false"], r["fused"], round(float(np.mean(r["anat_ious"])), 4) if r["anat_ious"] else ""])
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    write_summary(out, res)
    print((out / "summary.md").read_text(), flush=True)
    return 0


def _f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def write_summary(out: Path, res: dict) -> None:
    c, lab, m = res["representation_ceiling"], res["label_stats"], res.get("model")
    lines = [f"# PENGWIN X-ray run {res['run']}, fold {res['fold']}", "",
             "## Labels of the held-out CTs", "",
             f"- Fragments per image: mean {lab['fragments_per_image']['mean']:.2f}, "
             f"median {lab['fragments_per_image']['median']:.0f}, max {lab['fragments_per_image']['max']}",
             f"- Images with at least one secondary fragment: {lab['images_with_secondary_fragments']:.1%}",
             f"- Largest fragment of a bone carries id 1: {lab['largest_fragment_has_id_1']:.1%}",
             f"- Bone pixels in overlap (two or more fragments): {lab['overlap_share_of_bone_pixels']:.1%}", "",
             "## Results", "",
             "| Measure | Representation ceiling (ground truth through primary + secondary encoding) | "
             f"{'Fragment Query Network' if res.get('network') == 'querynet' else 'ConvNeXt U-Net, primary + secondary'} |",
             "|---|---|---|"]
    rows = [("Fragment IoU (image mean)", "fragment_iou_image_mean"), ("Fragment IoU (all fragments pooled)",
            "fragment_iou_pooled"), ("Anatomy IoU", "anatomy_iou"),
            ("False fragments per image", "false_fragments_per_image"),
            ("Fused fragments per image", "fused_fragments_per_image"),
            ("Recall in overlapping pixels", "recall_in_overlap"),
            ("Recall outside overlapping pixels", "recall_outside_overlap")]
    for name, k in rows:
        lines.append(f"| {name} | {_f(c.get(k))} | {_f(m.get(k)) if m else 'not trained'} |")
    for name in c["fragment_iou_by_size"]:
        cv = c["fragment_iou_by_size"][name]
        mv = m["fragment_iou_by_size"][name] if m else None
        lines.append(f"| Fragment IoU, {name} | {_f(cv['iou'])} (n {cv['n']}) | "
                     f"{(_f(mv['iou']) + ' (n ' + str(mv['n']) + ')') if mv else 'not trained'} |")
    if m:
        gap = m["recall_outside_overlap"] - m["recall_in_overlap"]
        lines += ["", "## Reading against the rule of Analysis/47 section 5", "",
                  f"- Recall outside overlap minus recall inside overlap: {gap:.3f} "
                  f"({'at least .10: overlap is a real gap' if gap >= 0.10 else 'below .10: overlap alone is not the main gap'})",
                  f"- Ceiling of the primary + secondary encoding: fragment IoU {_f(c['fragment_iou_image_mean'])}; "
                  f"every network using this encoding is capped there.",
                  f"- Training: {m['training_minutes']} min, {m['images_per_s']} images per second."]
        for ma, o in res.get("model_other_min_areas", {}).items():
            lines.append(f"- Smallest kept fragment {ma} px: fragment IoU {_f(o['fragment_iou_image_mean'])}, false "
                         f"{_f(o['false_fragments_per_image'])} per image, small-fragment IoU "
                         f"{_f(o['fragment_iou_by_size']['small (<1,500 px)']['iou'])}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
