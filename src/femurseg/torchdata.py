"""Images and masks for the PyTorch models (S04 onwards): a resized cache on local disk, a Dataset and augmentations.

Why a cache: reading one PNG from /kaggle/input takes about 0.1 s, and every model resizes the 1024 x 1536 images
to the same input size (768 x 512 = exactly half). The controller therefore reads every femur ONCE, resizes it and
writes three arrays to a local folder (default /tmp/femurseg_cache, never the Kaggle output):

  images.npy     (N, H, W) uint8   resized image (area interpolation)
  masks.npy      (N, H, W) uint8   resized mask: 0 = background, cls6 inside the fracture
  gt_bits.npy    (N, B)    uint8   released full-resolution fracture mask, bit-packed (for the metrics)
  meta.json      file list, sizes, and the fingerprint of the inputs

The fold processes open these arrays memory-mapped (shared, nothing is copied), so two folds on two GPUs and their
data-loader workers all read the same pages. Two runs started at the same time in one Kaggle session (a parallel
group of kaggle/run.py) share the cache too: a lock file makes the second wait while the first builds it.

Augmentations (training only; Report 03 §6): horizontal flip, small affine (scale 0.9-1.1, rotation +-10 degrees,
shift +-5%), brightness/contrast, gamma, and mild noise or blur. No vertical flip (anatomy). The image stays uint8
until it reaches the GPU, where normalize() turns it into the 3-channel ImageNet-normalised float tensor.

RefFemurDataset (Paper B, RefFrac; Analysis/08 §2.1) adds each femur's reference images: mirrored as the reference
table says, flipped together with the target, and each with its own draw of the other augmentations.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import FemurRecord, read_png
from .paths import build_index, find_data_root

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REF_SEED_OFFSET = 7919  # RefFemurDataset: the references' augmentation stream is seeded apart from the target's


# ------------------------------------------------------------------------------------------------ cache


def resize_pair(img: np.ndarray, msk: np.ndarray, size_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Resize an image (area interpolation) and its mask. The mask is resized as a fracture/background map with the
    same interpolation (pixel kept if at least half of it is fracture), then given the femur's class value, so it is
    centred exactly like the image (a nearest-neighbour resize would shift it by half a pixel)."""
    import cv2

    h, w = size_hw
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if msk.any():
        frac = cv2.resize((msk > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
        value = int(np.bincount(msk[msk > 0]).argmax())  # one class per femur in this dataset
        msk_small = frac.astype(np.uint8) * value
    else:
        msk_small = np.zeros((h, w), np.uint8)
    return small, msk_small


def cache_key(root: Path, records: list[FemurRecord], size_hw: tuple[int, int]) -> str:
    text = json.dumps([str(root), list(size_hw), [(r.split, r.file, r.cls6) for r in records]])
    return hashlib.md5(text.encode()).hexdigest()[:12]


@contextlib.contextmanager
def _cache_lock(cache_dir: Path):
    """Exclusive lock on <cache_dir>/.lock while a cache is checked and built (POSIX; a no-op elsewhere)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows: one process at a time is the only use there
        yield
        return
    with open(cache_dir / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build_cache(data_root: str | Path, records: list[FemurRecord], size_hw: tuple[int, int], cache_dir: str | Path,
                threads: int = 8) -> Path:
    """Write the resized cache for ``records`` (unless it already exists) and return its folder."""
    root = find_data_root(data_root)
    folder = Path(cache_dir) / f"{size_hw[0]}x{size_hw[1]}_{cache_key(root, records, size_hw)}"
    if (folder / "meta.json").exists():
        return folder
    with _cache_lock(Path(cache_dir)):
        if (folder / "meta.json").exists():  # built by another run while this one waited
            return folder
        return _write_cache(root, folder, records, size_hw, threads)


def _write_cache(root: Path, folder: Path, records: list[FemurRecord], size_hw: tuple[int, int], threads: int) -> Path:
    t0 = time.time()
    index = build_index(root)
    missing = [r.key for r in records if r.key not in index]
    if missing:
        from .paths import count_pngs, describe_folder

        raise FileNotFoundError(f"{len(missing)} of {len(records)} femurs of the fold file are not on disk, e.g. "
                                f"{missing[:3]}. Data root used: {root} ({count_pngs(root)} PNG images; "
                                f"{describe_folder(root)}). On Kaggle, check that 'utopianstar/dataset' is attached "
                                "under Input and that no other attached input has train/images and test/images.")
    tmp = folder.with_name(folder.name + ".part")
    tmp.mkdir(parents=True, exist_ok=True)
    first = read_png(index[records[0].key]["image"])
    full_hw = first.shape
    n, (h, w) = len(records), size_hw
    images = np.lib.format.open_memmap(tmp / "images.npy", "w+", np.uint8, (n, h, w))
    masks = np.lib.format.open_memmap(tmp / "masks.npy", "w+", np.uint8, (n, h, w))
    bits = np.lib.format.open_memmap(tmp / "gt_bits.npy", "w+", np.uint8, (n, (full_hw[0] * full_hw[1] + 7) // 8))

    def one(i: int) -> int:
        r = records[i]
        img = read_png(index[r.key]["image"])
        p = index[r.key]["mask"]
        msk = read_png(p) if p is not None else np.zeros_like(img)
        if img.shape != full_hw or msk.shape != full_hw:
            raise ValueError(f"{r.file}: image {img.shape} / mask {msk.shape}, expected {full_hw} like the others")
        if msk.any() and int(msk.max()) != r.cls6:
            raise ValueError(f"{r.file}: mask value {int(msk.max())} but class {r.cls6} in the fold file")
        images[i], masks[i] = resize_pair(img, msk, size_hw)
        bits[i] = np.packbits((msk > 0).ravel())
        return int((msk > 0).sum())

    with ThreadPoolExecutor(max_workers=threads) as ex:
        areas = list(ex.map(one, range(n)))
    for a in (images, masks, bits):
        a.flush()
    meta = {"files": [[r.split, r.file] for r in records], "cls6": [r.cls6 for r in records], "area_gt": areas,
            "size_hw": list(size_hw), "full_hw": list(full_hw), "data_root": str(root),
            "seconds": round(time.time() - t0, 1)}
    (tmp / "meta.json").write_text(json.dumps(meta))
    tmp.rename(folder)  # complete caches only: a crash leaves a .part folder, which is rebuilt next time
    return folder


class Cache:
    """Read-only, memory-mapped view of a cache folder."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.meta = meta
        self.size_hw = tuple(meta["size_hw"])
        self.full_hw = tuple(meta["full_hw"])
        self.images = np.load(self.folder / "images.npy", mmap_mode="r")
        self.masks = np.load(self.folder / "masks.npy", mmap_mode="r")
        self.bits = np.load(self.folder / "gt_bits.npy", mmap_mode="r")
        self.row = {(s, f): i for i, (s, f) in enumerate(meta["files"])}

    def rows(self, records: list[FemurRecord]) -> list[int]:
        return [self.row[r.key] for r in records]

    def gt_full(self, row: int) -> np.ndarray:
        """Released fracture mask at full resolution, as booleans."""
        h, w = self.full_hw
        return np.unpackbits(self.bits[row], count=h * w).reshape(h, w).astype(bool)


# ---------------------------------------------------------------------------------------------- dataset


def train_transforms(seed: int | None = None, flip: bool = True):
    """The training augmentations. flip=False leaves out the horizontal flip (RefFemurDataset flips the target and its
    references together itself); the default is the pipeline of every model of Step 2 and Paper A."""
    import albumentations as A
    import cv2

    return A.Compose(([A.HorizontalFlip(p=0.5)] if flip else []) + [
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-10, 10), border_mode=cv2.BORDER_CONSTANT,
                 fill=0, fill_mask=0, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.OneOf([A.GaussNoise(std_range=(0.02, 0.06), p=1.0), A.GaussianBlur(blur_limit=(3, 5), p=1.0)], p=0.3),
    ], seed=seed)


class FemurDataset:
    """(image uint8 (1, H, W), mask uint8 (H, W), cls6) for the given cache rows; augmented when ``augment``."""

    def __init__(self, cache: Cache, rows: list[int], augment: bool, seed: int | None = None):
        self.cache, self.rows = cache, list(rows)
        self.aug = train_transforms(seed) if augment else None
        self.cls6 = [cache.meta["cls6"][i] for i in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        import torch

        row = self.rows[i]
        img, msk = np.array(self.cache.images[row]), np.array(self.cache.masks[row])
        if self.aug is not None:
            t = self.aug(image=img, mask=msk)
            img, msk = t["image"], t["mask"]
        return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(msk)), self.cls6[i]


class RefFemurDataset(FemurDataset):
    """(image (1, H, W), mask (H, W), cls6, references (k, 1, H, W)), all uint8 but cls6, for RefFrac (Paper B).

    ``refs`` gives, per item, its references as (cache row, mirrored) pairs (refnet.RefTable.sources). Each reference
    is mirrored left-right when the table says so (pelvis on the target's side). In training (``augment``):
      1. the target and all its references are flipped left-right together with probability 0.5, so the references
         keep the orientation the table chose (Analysis/07 §3.6);
      2. the target then gets the other augmentations of train_transforms, as every other model;
      3. each reference gets its own, independent draw of those augmentations (Analysis/08 §2.1).
    Without ``augment`` (prediction) every image is used as cached, apart from the table's mirroring."""

    def __init__(self, cache: Cache, rows: list[int], refs: list[list[tuple[int, bool]]], augment: bool,
                 seed: int | None = None):
        super().__init__(cache, rows, augment=False)
        if len(refs) != len(self.rows) or len({len(r) for r in refs}) > 1:
            raise ValueError("RefFemurDataset: every femur needs the same number of references")
        self.refs = [list(r) for r in refs]
        self.augment = augment
        self.aug = train_transforms(seed, flip=False) if augment else None
        self.ref_aug = train_transforms(None if seed is None else seed + REF_SEED_OFFSET, flip=False) if augment else None

    def __getitem__(self, i: int):
        import torch

        from .refnet import reference_image

        row = self.rows[i]
        img, msk = np.array(self.cache.images[row]), np.array(self.cache.masks[row])
        refs = [reference_image(self.cache.images, r, m) for r, m in self.refs[i]]
        if self.augment:
            if np.random.random() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
                refs = [r[:, ::-1] for r in refs]
            t = self.aug(image=np.ascontiguousarray(img), mask=np.ascontiguousarray(msk))
            img, msk = t["image"], t["mask"]
            refs = [self.ref_aug(image=np.ascontiguousarray(r))["image"] for r in refs]
        stack = np.stack([np.ascontiguousarray(r) for r in refs])[:, None]
        return (torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(msk)),
                self.cls6[i], torch.from_numpy(stack))


def worker_init_fn(worker_id: int) -> None:
    """Give every data-loader worker its own augmentation random stream (torch seeds each worker differently)."""
    import random

    import cv2
    import torch

    cv2.setNumThreads(1)  # one thread per worker: the workers already run in parallel on the few CPU cores
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    if info is not None and getattr(info.dataset, "aug", None) is not None:
        info.dataset.aug.set_random_seed(seed)
    if info is not None and getattr(info.dataset, "ref_aug", None) is not None:  # RefFemurDataset
        info.dataset.ref_aug.set_random_seed((seed + REF_SEED_OFFSET) % 2**32)


def normalize(x, device):
    """uint8 (B, 1, H, W) -> float (B, 3, H, W), ImageNet-normalised, on ``device`` (grey copied to 3 channels)."""
    import torch

    x = x.to(device, non_blocking=True).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def normalize_augmented(x, device, p: float | None = None):
    """normalize() with the causality-inspired intensity augmentation (femurseg.intensity) applied to each training
    image with probability p (default AUG_PROB) before the ImageNet normalisation."""
    import torch

    from .intensity import AUG_PROB, intensity_augment

    x = x.to(device, non_blocking=True).float().div_(255.0).expand(-1, 3, -1, -1)
    x = intensity_augment(x, AUG_PROB if p is None else p)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
