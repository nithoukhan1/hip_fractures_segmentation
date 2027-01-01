"""PENGWIN X-ray data: file discovery, CT folds, label decoding, pre-processing and a torch Dataset.

Label format (official pengwin_utils.py, confirmed on the Kaggle copy 2027-01-01): uint32 images; bit
10 * (category - 1) + fragment is set where that fragment is, category SA = 1 (sacrum), LI = 2 (left hip bone),
RI = 3 (right hip bone), fragment = 1..10. Bit 0 and bit 31 are never used. Fragments may overlap (several bits in
one pixel). Fragment numbers are identifiers, not ranks: the matching metric does not depend on them.

Training representation of this headroom run (the family of the best challenge entries, SMILE and MedIG):
for each bone, one "primary" channel (the largest fragment of that bone in the image) and one "secondary" channel
(the union of all its other fragments), six sigmoid channels. Fragments are recovered from the secondary channel
by connected components, which is exactly where touching or overlapping fragments can fuse.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np

BONES = ("SA", "LI", "RI")
CATEGORY_ID = {"SA": 1, "LI": 2, "RI": 3}
N_FRAG = 10
NAME_RE = re.compile(r"^(\d{3})_(\d{4})\.tif$")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_FOLDS = REPO / "splits" / "pengwin_folds_v1.csv"


def bit(category_id: int, fragment_id: int) -> int:
    return 10 * (category_id - 1) + fragment_id


# ---------------------------------------------------------------- files and folds
def find_pairs(root: str | os.PathLike) -> dict[str, tuple[str, str]]:
    """{'001_0000': (image path, label path)} for the training set below root.

    Only folders BELOW root decide the side (the Kaggle root itself lies under /kaggle/input)."""
    root = str(root)
    side: dict[str, dict[str, str]] = {"input": {}, "output": {}}
    for d, _, files in os.walk(root):
        parts = os.path.relpath(d, root).replace("\\", "/").split("/")
        if "train" not in parts or any(p.lower().startswith("single") for p in parts):
            continue  # the Kaggle copy also holds a "Single example" folder: training pairs only
        s = next((p for p in reversed(parts) if p in ("input", "output")), None)
        if s is None:
            continue
        for f in files:
            if NAME_RE.match(f):
                side[s][f[:-4]] = os.path.join(d, f)
    keys = sorted(set(side["input"]) & set(side["output"]))
    return {k: (side["input"][k], side["output"][k]) for k in keys}


def read_folds(path: str | os.PathLike = DEFAULT_FOLDS) -> dict[str, int]:
    with open(path, newline="") as fh:
        return {r["ct"]: int(r["fold"]) for r in csv.DictReader(fh)}


def split_keys(pairs: dict, folds: dict[str, int], fold: int) -> tuple[list[str], list[str]]:
    cts = {k[:3] for k in pairs}
    unknown = sorted(cts - set(folds))
    if unknown:
        raise ValueError(f"CTs not in the folds file: {unknown[:5]}")
    train = [k for k in pairs if folds[k[:3]] != fold]
    val = [k for k in pairs if folds[k[:3]] == fold]
    return sorted(train), sorted(val)


def pick_views(keys: list[str], per_ct: int) -> list[str]:
    """per_ct evenly spaced views of every CT (views 250-499 hold simulated wires and screws, so both halves are
    covered)."""
    by_ct: dict[str, list[str]] = {}
    for k in keys:
        by_ct.setdefault(k[:3], []).append(k)
    out = []
    for ct, ks in sorted(by_ct.items()):
        ks = sorted(ks)
        idx = np.linspace(0, len(ks) - 1, num=min(per_ct, len(ks))).round().astype(int)
        out += [ks[i] for i in sorted(set(idx.tolist()))]
    return out


# ---------------------------------------------------------------- reading and decoding
def read_tif(path: str) -> np.ndarray:
    import tifffile

    return tifffile.imread(path)


def decode_label(seg: np.ndarray) -> dict[str, list[tuple[int, np.ndarray]]]:
    """{bone: [(fragment id, bool mask), ...]} for the fragments present."""
    seg = seg.astype(np.uint32)
    out: dict[str, list[tuple[int, np.ndarray]]] = {}
    for b in BONES:
        frags = []
        for f in range(1, N_FRAG + 1):
            m = ((seg >> np.uint32(bit(CATEGORY_ID[b], f))) & np.uint32(1)).astype(bool)
            if m.any():
                frags.append((f, m))
        out[b] = frags
    return out


def overlap_map(seg: np.ndarray) -> np.ndarray:
    """True where two or more fragments overlap."""
    s = seg.astype("<u4")
    bits = np.unpackbits(s.view(np.uint8).reshape(s.shape + (4,)), axis=-1)
    return bits.sum(axis=-1) >= 2


def targets_from_label(frags: dict[str, list[tuple[int, np.ndarray]]], shape) -> np.ndarray:
    """(6, H, W) uint8: for SA, LI, RI in turn, the primary (largest) fragment and the union of the others."""
    t = np.zeros((6,) + tuple(shape), dtype=np.uint8)
    for i, b in enumerate(BONES):
        fl = frags.get(b, [])
        if not fl:
            continue
        areas = [m.sum() for _, m in fl]
        j = int(np.argmax(areas))
        t[2 * i] = fl[j][1]
        for k, (_, m) in enumerate(fl):
            if k != j:
                t[2 * i + 1] |= m
    return t


def preprocess(img: np.ndarray, lo: float = 0.01, hi: float = 0.99, invert: bool = False) -> np.ndarray:
    """Organisers' recipe: negative log, min-max to [0, 1], then a quantile window. Returns float32 in [0, 1]."""
    x = img.astype(np.float64)
    x = x - x.min() + 0.01
    x = -np.log(x)
    x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
    a, b = np.quantile(x, [lo, hi])
    x = np.clip((x - a) / max(b - a, 1e-8), 0, 1)
    if invert:
        x = 1.0 - x
    return x.astype(np.float32)


def fragment_stack(seg: np.ndarray) -> np.ndarray:
    """(3, 10, H, W) uint8: [bone, fragment number - 1] = that fragment's mask (zeros where absent)."""
    out = np.zeros((len(BONES), N_FRAG, *seg.shape), np.uint8)
    for b, bone in enumerate(BONES):
        for f in range(1, N_FRAG + 1):
            out[b, f - 1] = (seg >> np.uint32(bit(CATEGORY_ID[bone], f))) & 1
    return out


class PengwinDataset:
    """Returns (image (1, H, W) float32, targets (6, H, W) uint8, key). Intensity augmentation here; the geometric
    augmentation runs on the GPU in the training loop.

    Repeatable: the augmentation of a view depends only on (seed, epoch, view), never on the worker or the clock.
    The sampler passes index = epoch * len(dataset) + view (see EpochSampler)."""

    def __init__(self, pairs: dict, keys: list[str], train: bool, seed: int = 0, target: str = "six"):
        """target "six": primary + secondary per bone (6, H, W); "fragments": one mask per bone and fragment
        number (3, 10, H, W), for the Fragment Query Network."""
        self.pairs, self.keys, self.train, self.seed, self.target = pairs, list(keys), train, int(seed), target

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        epoch, j = divmod(int(i), len(self.keys))
        k = self.keys[j]
        ip, lp = self.pairs[k]
        img, seg = read_tif(ip), read_tif(lp)
        if self.train:
            rng = np.random.default_rng([self.seed, epoch, j])
            x = preprocess(img, lo=rng.uniform(0, 0.05), hi=rng.uniform(0.95, 1.0), invert=rng.random() < 0.5)
            if rng.random() < 0.5:
                x = np.clip(x ** rng.uniform(0.7, 1.5), 0, 1)
            if rng.random() < 0.3:
                x = np.clip(x + rng.normal(0, rng.uniform(0.01, 0.04), x.shape), 0, 1).astype(np.float32)
        else:
            x = preprocess(img)
        t = fragment_stack(seg) if self.target == "fragments" else targets_from_label(decode_label(seg), seg.shape)
        return x[None].astype(np.float32), t, k


class EpochSampler:
    """Seeded order of training views, one epoch per pass of the data loader.

    per_epoch = 0: every training view exactly once per epoch, in a new seeded order each epoch.
    per_epoch > 0: that many views per epoch, drawn with replacement (the Step 78 setting), seeded.
    Yields epoch * n + view, so the dataset can seed each view's augmentation by (seed, epoch, view)."""

    def __init__(self, n: int, per_epoch: int, seed: int):
        self.n, self.per_epoch, self.seed, self.epoch = n, int(per_epoch), int(seed), 0

    def __len__(self):
        return self.per_epoch or self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, 7919, self.epoch])
        idx = rng.permutation(self.n) if self.per_epoch == 0 else rng.integers(0, self.n, self.per_epoch)
        base, self.epoch = self.epoch * self.n, self.epoch + 1
        return iter((base + idx).tolist())
