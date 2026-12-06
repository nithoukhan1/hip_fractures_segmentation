"""Fracture pretraining of the ConvNeXt U-Net on public wrist radiographs (Analysis/19).

Plain words: before it ever sees a hip, the ConvNeXt U-Net (encoder, decoder and classifier head, unchanged) learns
what broken bone looks like on 20,327 x-rays of the GRAZPEDWRI-DX wrist dataset (Nagy et al., Scientific Data 2022,
figshare 10.6084/m9.figshare.14825193, CC BY 4.0), where radiologists drew a box around every fracture. Its mask
output learns to fill the fracture boxes; its six class outputs learn six findings of each x-ray (fracture,
periosteal reaction, metal, pronator sign, soft-tissue swelling, bone anomaly). The hip training then starts from
these weights instead of the ImageNet weights; only the last layer of the class head (six hip classes) starts
fresh. No hip x-ray, and nothing of the HUSJA-UA data, is used in this stage.

Steps:
  1. find the source: the figshare record's files (downloaded with the Kaggle notebook's Internet), or a folder
     that already holds the zips (an attached Kaggle dataset, or the tests' small fake);
  2. prepare: every image -> 8-bit (0.5-99.5 percentile window of the 16-bit PNG), fitted into PRE_H x PRE_W
     without changing its shape (zero padding), saved as PNG; its YOLO boxes moved the same way (PASCAL VOC XML is
     read when a source has no YOLO labels); index.csv lists file, split, the six findings and the boxes;
  3. train: AdamW, warm-up then cosine, mixed precision, all GPUs of the session (DataParallel); loss = binary
     cross-entropy + Dice of the fracture-box mask + binary cross-entropy of the six findings; a fixed 5% of the
     patients (dataset.csv) is held out to check that the network learnt fractures (AUC of the fracture finding,
     Dice of the box mask);
  4. save the weights and a record (pretrain_meta.json, pretrain_curve.csv) for the run folder.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

FIGSHARE_ARTICLE = 14825193
FIGSHARE_API = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}"
SOURCE_DOI = "10.6084/m9.figshare.14825193"
# YOLO class order of the dataset's yolov5/meta.yaml (alphabetical, Nagy et al. 2022 Table 1); used when the source
# has no meta.yaml
YOLO_NAMES = ["boneanomaly", "bonelesion", "foreignbody", "fracture", "metal", "periostealreaction", "pronatorsign",
              "softtissue", "text"]
FINDINGS = ["fracture", "periostealreaction", "metal", "pronatorsign", "softtissue", "boneanomaly"]  # = 6 outputs
MASK_CLASS = "fracture"
PRE_H, PRE_W = 640, 512           # same height:width shape as the hip training size 768 x 512 (multiples of 32)
VAL_SHARE = 0.05                  # patients held out to check the pretraining
SKIP_FILES = ("supervisely", "notebook")  # parts of the record that hold nothing this stage reads
LOW_PCT, HIGH_PCT = 0.5, 99.5


# ---------------------------------------------------------------------------------------------- source


def figshare_files(api: str = FIGSHARE_API, timeout: int = 60) -> list[dict]:
    """[{name, size, download_url, md5}] of the figshare record."""
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "research-client"}),
                                timeout=timeout) as r:
        d = json.load(r)
    return [{"name": f["name"], "size": int(f.get("size", 0)), "url": f["download_url"],
             "md5": f.get("computed_md5") or f.get("supplied_md5") or ""} for f in d.get("files", [])]


def download(url: str, dest: Path, size: int = 0, tries: int = 5, chunk: int = 1 << 22) -> Path:
    """Download with resume (HTTP Range) and retries; returns dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if size and have == size:
            return dest
        req = urllib.request.Request(url, headers={"User-Agent": "research-client",
                                                   **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "ab" if have and r.status == 206 else "wb") as f:
                while True:
                    b = r.read(chunk)
                    if not b:
                        break
                    f.write(b)
            if not size or dest.stat().st_size == size:
                return dest
        except Exception as e:  # noqa: BLE001 - network errors of any kind: retry
            print(f"download {dest.name}: attempt {attempt} failed: {e}", flush=True)
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {url} to {dest} after {tries} attempts")


def wanted(name: str) -> bool:
    low = name.lower()
    return not any(s in low for s in SKIP_FILES)


def source_files(source: str, tmp: Path) -> list[Path]:
    """The files of the source, smallest first (labels before images): downloaded from figshare when source is
    'figshare', else the .zip/.csv files of the folder ``source``."""
    if source == "figshare":
        files = sorted((f for f in figshare_files() if wanted(f["name"])), key=lambda f: f["size"])
        print("GRAZPEDWRI-DX files: " + ", ".join(f"{f['name']} ({f['size'] / 1e9:.2f} GB)" for f in files), flush=True)
        return [("figshare", f, tmp / "download" / f["name"]) for f in files]
    folder = Path(source)
    if not folder.is_dir():
        raise FileNotFoundError(f"fracture pretraining source {source}: not a folder and not 'figshare'")
    paths = sorted((p for p in folder.rglob("*") if p.suffix.lower() in (".zip", ".csv") and wanted(p.name)),
                   key=lambda p: p.stat().st_size)
    if not paths:
        raise FileNotFoundError(f"fracture pretraining source {source}: no .zip or .csv files")
    return [("local", None, p) for p in paths]


# ---------------------------------------------------------------------------------------------- labels


def parse_names(text: str) -> list[str]:
    """Class names from a YOLO meta.yaml/data.yaml (list or mapping form)."""
    m = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    names = {}
    block = re.split(r"names\s*:\s*\n", text, maxsplit=1)
    if len(block) == 2:
        for line in block[1].splitlines():
            mm = re.match(r"\s+(\d+)\s*:\s*['\"]?([\w\-]+)", line)
            if mm:
                names[int(mm.group(1))] = mm.group(2)
            elif line.strip() and not line.startswith((" ", "\t")):
                break
    return [names[i] for i in sorted(names)] if names else []


def parse_yolo(text: str, names: list[str]) -> list[tuple[str, float, float, float, float]]:
    """YOLO lines 'cls xc yc w h' (normalised) -> [(name, x0, y0, x1, y1)] normalised corners."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, xc, yc, w, h = int(float(p[0])), *map(float, p[1:5])
        if 0 <= c < len(names):
            out.append((names[c], xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    return out


def parse_voc(text: str) -> list[tuple[str, float, float, float, float]]:
    """PASCAL VOC XML -> [(name, x0, y0, x1, y1)] normalised corners."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(text)
    w = float(root.findtext("size/width") or 0)
    h = float(root.findtext("size/height") or 0)
    if w <= 0 or h <= 0:
        return []
    out = []
    for o in root.iter("object"):
        b = o.find("bndbox")
        if b is None:
            continue
        x0, y0, x1, y1 = (float(b.findtext(k) or 0) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append(((o.findtext("name") or "").strip().lower(), x0 / w, y0 / h, x1 / w, y1 / h))
    return out


# ---------------------------------------------------------------------------------------------- images


def to_uint8(img: np.ndarray) -> np.ndarray:
    """16-bit (or 8-bit) grey or colour image -> 8-bit grey, 0.5-99.5 percentile window."""
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img[::4, ::4], [LOW_PCT, HIGH_PCT])  # every 4th pixel: same window, 16x faster
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def letterbox(img: np.ndarray, size_hw: tuple[int, int] = (PRE_H, PRE_W)) -> tuple[np.ndarray, tuple[float, int, int]]:
    """Fit the image into size_hw without changing its shape; zero padding split evenly. Returns the image and
    (scale, pad_y, pad_x, new_h, new_w) for moving normalised boxes (box_to_pixels)."""
    import cv2

    H, W = size_hw
    h, w = img.shape[:2]
    s = min(H / h, W / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((H, W), np.uint8)
    py, px = (H - nh) // 2, (W - nw) // 2
    out[py:py + nh, px:px + nw] = small
    return out, (nh / h, py, px, nh, nw)


def box_to_pixels(box: tuple[float, float, float, float], geo) -> tuple[int, int, int, int]:
    """Normalised corners of the original image -> pixel corners in the letterboxed image (clipped)."""
    _, py, px, nh, nw = geo
    x0, y0, x1, y1 = box
    xs = sorted((px + x0 * nw, px + x1 * nw))
    ys = sorted((py + y0 * nh, py + y1 * nh))
    return (int(max(px, math.floor(xs[0]))), int(max(py, math.floor(ys[0]))),
            int(min(px + nw, math.ceil(xs[1]))), int(min(py + nh, math.ceil(ys[1]))))


def box_mask(boxes: list[tuple[int, int, int, int]], size_hw: tuple[int, int] = (PRE_H, PRE_W)) -> np.ndarray:
    m = np.zeros(size_hw, np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 1
    return m


def patient_split(stem: str, patient: str | None) -> str:
    key = patient if patient else stem
    h = int(hashlib.md5(f"grazpedwri:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < VAL_SHARE else "train"


# ---------------------------------------------------------------------------------------------- prepare


def prepare(source: str, out_dir: str | Path, threads: int = 4, keep_downloads: bool = False,
            limit: int = 0) -> dict:
    """Steps 1-2: read the source and write <out_dir>/images/*.png and <out_dir>/index.csv. Returns a summary.
    Already prepared (index.csv present) -> read the summary back."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    out_dir = Path(out_dir)
    done_flag = out_dir / "prepare_summary.json"
    if done_flag.exists() and (out_dir / "index.csv").exists():
        return json.loads(done_flag.read_text())
    t0 = time.time()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    items = source_files(source, out_dir)
    names, yolo, voc, patients, images = list(YOLO_NAMES), {}, {}, {}, 0
    names_from = "default (Nagy et al. 2022)"
    index_rows: list[dict] = []
    files_used: list[dict] = []

    def read_labels(zf: zipfile.ZipFile) -> None:
        nonlocal names, names_from
        for n in zf.namelist():
            low = n.lower()
            if low.endswith((".yaml", ".yml")) and "yolo" in low:
                got = parse_names(zf.read(n).decode("utf-8", "replace"))
                if got:
                    names, names_from = got, n
        for n in zf.namelist():
            low, stem = n.lower(), Path(n).stem
            if low.endswith(".txt") and "yolo" in low:
                yolo[stem] = zf.read(n).decode("utf-8", "replace")
            elif low.endswith(".xml") and "voc" in low:
                voc[stem] = zf.read(n).decode("utf-8", "replace")
            elif low.endswith("dataset.csv"):
                read_csv(zf.read(n).decode("utf-8", "replace"))

    def read_csv(text: str) -> None:
        for r in csv.DictReader(io.StringIO(text)):
            stem = Path(r.get("filestem") or r.get("filename") or r.get("file") or "").stem
            pid = r.get("patient_id") or r.get("patientid") or r.get("patient") or ""
            if stem:
                patients[stem] = pid

    def convert(job: tuple[str, bytes]) -> dict | None:
        stem, raw = job
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        small, geo = letterbox(to_uint8(img))
        cv2.imwrite(str(out_dir / "images" / f"{stem}.png"), small)
        return {"stem": stem, "geo": geo, "orig_hw": img.shape[:2]}

    # one file at a time (smallest first, so the label files come before the image files): download, read its
    # labels, convert its images, delete the download; the boxes are matched to the images at the end
    converted: dict[str, dict] = {}
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for kind, meta, path in items:
            if kind == "figshare":
                download(meta["url"], path, meta["size"])
            files_used.append({"name": path.name, "bytes": path.stat().st_size})
            if path.suffix.lower() == ".csv":
                read_csv(path.read_text("utf-8", "replace"))
                continue
            if not zipfile.is_zipfile(path):
                raise ValueError(f"{path.name}: not a zip file (multi-part or other archives are not supported)")
            with zipfile.ZipFile(path) as zf:
                read_labels(zf)
                members = [n for n in zf.namelist() if n.lower().endswith(".png") and "/." not in n]
                batch: list[tuple[str, bytes]] = []
                for n in members + [None]:
                    if n is not None and not (limit and images >= limit):
                        batch.append((Path(n).stem, zf.read(n)))
                        images += 1
                    if batch and (n is None or len(batch) >= 64 or (limit and images >= limit)):
                        for res in pool.map(convert, batch):
                            if res:
                                converted[res["stem"]] = res
                        batch = []
            if kind == "figshare" and not keep_downloads:
                path.unlink()  # free the disk: the prepared images are all that is needed
    for stem in sorted(converted):
        res = converted[stem]
        geo = res["geo"]
        boxes = parse_yolo(yolo[stem], names) if stem in yolo else (parse_voc(voc[stem]) if stem in voc else None)
        labelled = boxes is not None
        boxes = boxes or []
        found = {f: int(any(b[0] == f for b in boxes)) for f in FINDINGS}
        frac = [box_to_pixels(b[1:], geo) for b in boxes if b[0] == MASK_CLASS]
        index_rows.append({"stem": stem, "split": patient_split(stem, patients.get(stem)), "labelled": int(labelled),
                           **found, "fracture_boxes": json.dumps(frac), "orig_h": res["orig_hw"][0],
                           "orig_w": res["orig_hw"][1]})
    if not index_rows:
        raise RuntimeError(f"fracture pretraining source {source}: no PNG images found in {[f["name"] for f in files_used]}")
    with open(out_dir / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(index_rows)
    summary = {"source": source if source != "figshare" else f"figshare {SOURCE_DOI}", "licence": "CC BY 4.0",
               "files": files_used, "class_names": names, "class_names_from": names_from,
               "images": len(index_rows), "labelled": sum(r["labelled"] for r in index_rows),
               "label_source": "yolo" if yolo else ("voc" if voc else "none"),
               "patients_known": sum(1 for r in index_rows if patients.get(r["stem"])),
               "split": {s: sum(r["split"] == s for r in index_rows) for s in ("train", "val")},
               "findings": {f: sum(r[f] for r in index_rows) for f in FINDINGS},
               "fracture_boxes": sum(len(json.loads(r["fracture_boxes"])) for r in index_rows),
               "size_hw": [PRE_H, PRE_W], "prepare_seconds": round(time.time() - t0, 1)}
    if summary["labelled"] < 0.5 * summary["images"]:
        raise RuntimeError(f"fracture pretraining: only {summary['labelled']} of {summary['images']} images have "
                           f"labels (YOLO {len(yolo)}, VOC {len(voc)} label files found); see the source's layout")
    done_flag.write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------------------------- dataset


def read_index(out_dir: str | Path) -> list[dict]:
    rows = list(csv.DictReader(open(Path(out_dir) / "index.csv")))
    return [r for r in rows if r["labelled"] == "1"]


class FracturePretrainDataset:
    """(image uint8 (1, H, W), fracture-box mask uint8 (H, W), findings float (6,)), with the hip training's
    augmentations when ``augment``."""

    def __init__(self, out_dir: str | Path, rows: list[dict], augment: bool, seed: int | None = None):
        from .torchdata import train_transforms

        self.dir = Path(out_dir) / "images"
        self.rows = rows
        self.aug = train_transforms(seed) if augment else None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        import cv2
        import torch

        r = self.rows[i]
        img = cv2.imread(str(self.dir / f"{r['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        msk = box_mask([tuple(b) for b in json.loads(r["fracture_boxes"])], img.shape[:2])
        if self.aug is not None:
            t = self.aug(image=img, mask=msk)
            img, msk = t["image"], t["mask"]
        y = torch.tensor([float(r[f]) for f in FINDINGS])
        return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(msk)), y


# ---------------------------------------------------------------------------------------------- loss and training


def pretrain_loss(out: dict, mask, y):
    """BCE + Dice of the fracture-box mask, plus BCE of the six findings."""
    import torch.nn.functional as F
    from segmentation_models_pytorch.losses import DiceLoss

    seg = out["seg"].float()
    target = mask.float().unsqueeze(1)
    parts = {"seg_bce": F.binary_cross_entropy_with_logits(seg, target),
             "seg_dice": DiceLoss(mode="binary", from_logits=True)(seg, target),
             "findings_bce": F.binary_cross_entropy_with_logits(out["cls"].float(), y.float())}
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def evaluate(model, dl, dev, amp: bool) -> dict:
    """AUC of the fracture finding and Dice of the box mask (fractured images) on the held-out patients."""
    import torch

    from .torchdata import normalize

    model.eval()
    ys, ss, inter, total = [], [], 0.0, 0.0
    with torch.no_grad():
        for x, m, y in dl:
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                out = model(normalize(x, dev))
            ys.append(y[:, 0].numpy())
            ss.append(torch.sigmoid(out["cls"].float()[:, 0]).cpu().numpy())
            pred = (torch.sigmoid(out["seg"].float()[:, 0]) >= 0.5).cpu()
            frac = y[:, 0] > 0
            mm = m.bool()
            inter += float((pred & mm)[frac].sum())
            total += float(pred[frac].sum() + mm[frac].sum())
    y, s = np.concatenate(ys), np.concatenate(ss)
    return {"val_fracture_auc": round(auc(y, s), 4), "val_box_dice": round(2 * inter / max(total, 1.0), 4)}


def init_from(model, path: str | Path) -> dict:
    """Load fracture-pretrained weights into a ConvNeXt U-Net: everything except the last layer of the class head
    (six findings there, six hip classes here), which keeps its fresh initialisation. Returns what was loaded."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    own = model.state_dict()
    skip = [k for k in state if k.startswith("body.classification_head.fc.")]
    use = {k: v for k, v in state.items() if k not in skip}
    bad = [k for k, v in use.items() if k not in own or own[k].shape != v.shape]
    if bad:
        raise ValueError(f"{path}: {len(bad)} tensors do not fit the network, e.g. {bad[:3]}")
    missing = [k for k in own if k not in use]
    if any(not k.startswith("body.classification_head.fc.") for k in missing):
        raise ValueError(f"{path}: the network has tensors the file lacks, e.g. {missing[:3]}")
    model.load_state_dict(use, strict=False)
    return {"loaded_tensors": len(use), "fresh_tensors": missing, "file": str(path)}


def pretrain(net_text: str, data_dir: str | Path, weights_out: str | Path, record_dir: str | Path, epochs: int = 5,
             batch: int = 16, lr: float = 2e-4, weight_decay: float = 0.05, warmup_epochs: float = 0.5,
             workers: int = 4, seed: int = 2026, device: str = "cuda", amp: bool = True, pretrained: bool = True,
             max_steps: int = 0) -> dict:
    """Step 3-4: train the ConvNeXt U-Net (net_text = 'm0:<timm model>') on the prepared images; save the weights
    (without the DataParallel prefix) and the record. max_steps > 0: stop each epoch after that many steps (tests)."""
    import torch
    from torch.utils.data import DataLoader

    from .nets import build_net, param_groups, parse_net
    from .torchdata import normalize, worker_init_fn

    t0 = time.time()
    record_dir, weights_out = Path(record_dir), Path(weights_out)
    record_dir.mkdir(parents=True, exist_ok=True)
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = parse_net(net_text)
    if spec.kind != "m0":
        raise ValueError(f"fracture pretraining is defined for the ConvNeXt U-Net (m0:<timm>), not {net_text}")
    rows = read_index(data_dir)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"] or train[: max(1, len(train) // 20)]
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp = amp and dev.type == "cuda"
    model = build_net(spec, pretrained=pretrained).to(dev).to(memory_format=torch.channels_last)
    n_gpu = torch.cuda.device_count() if dev.type == "cuda" else 0
    run_model = torch.nn.DataParallel(model) if n_gpu > 1 else model
    gen = torch.Generator()
    gen.manual_seed(seed)
    # fresh worker processes: forked workers can hang on OpenCV's thread pool, which prepare() has already used
    ctx = "spawn" if workers > 0 else None
    dl = DataLoader(FracturePretrainDataset(data_dir, train, augment=True, seed=seed), batch_size=batch, shuffle=True,
                    drop_last=True, num_workers=workers, pin_memory=dev.type == "cuda", worker_init_fn=worker_init_fn,
                    persistent_workers=workers > 0, generator=gen, multiprocessing_context=ctx)
    vdl = DataLoader(FracturePretrainDataset(data_dir, val, augment=False), batch_size=batch, shuffle=False,
                     num_workers=workers, multiprocessing_context=ctx)
    steps_per_epoch = min(len(dl), max_steps) if max_steps else len(dl)
    total = max(1, epochs * steps_per_epoch)
    warm = max(1, int(round(warmup_epochs * steps_per_epoch)))
    opt = torch.optim.AdamW(param_groups(model, weight_decay), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"fracture pretraining: {len(train)} training and {len(val)} held-out wrist x-rays, {epochs} epochs x "
          f"{steps_per_epoch} steps of {batch}, {n_gpu or 1} {'GPU' if n_gpu else dev.type}", flush=True)
    curve = []
    for epoch in range(1, epochs + 1):
        run_model.train()
        te, sums, n = time.time(), {}, 0
        for i, (x, m, y) in enumerate(dl):
            if max_steps and i >= max_steps:
                break
            x = normalize(x, dev)
            m, y = m.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                out = run_model(x)
            loss, parts = pretrain_loss(out, m, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        if not math.isfinite(sums.get("loss", float("nan"))):
            raise RuntimeError(f"fracture pretraining: the loss is not finite in epoch {epoch}")
        row = {"epoch": epoch, "lr": round(opt.param_groups[0]["lr"], 8),
               **{k: round(v / max(n, 1), 5) for k, v in sums.items()}, "seconds": round(time.time() - te, 1),
               **evaluate(model, vdl, dev, amp)}
        curve.append(row)
        print("fracture pretraining " + " ".join(f"{a} {b}" for a, b in row.items()), flush=True)
    torch.save(model.state_dict(), weights_out)
    with open(record_dir / "pretrain_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    meta = {"net": net_text, "epochs": epochs, "batch": batch, "lr": lr, "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs, "seed": seed, "amp": amp, "gpus": n_gpu, "train_images": len(train),
            "val_images": len(val), "findings": FINDINGS, "mask": f"filled '{MASK_CLASS}' boxes",
            "final": curve[-1], "weights": str(weights_out), "minutes": round((time.time() - t0) / 60, 2)}
    (record_dir / "pretrain_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def threads_default() -> int:
    return max(1, min(8, os.cpu_count() or 2))
