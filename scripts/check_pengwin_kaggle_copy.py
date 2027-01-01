"""Check that a Kaggle copy of the PENGWIN X-ray training set (task 2) is complete
and identical to the official Zenodo release (record 10913196, train.zip).

Run in a Kaggle notebook (CPU is enough) with the dataset attached and Internet on:

    !pip -q install tifffile remotezip
    !python hip_fractures_segmentation/scripts/check_pengwin_kaggle_copy.py \
        --root /kaggle/input/datasets/anaklusm0s/xray-pengwin

What it checks (each line ends PASS, FAIL or INFO):
  1. File counts: 50,000 input images and 50,000 label images expected
     (100 CTs x 500 views), every input has a label with the same name.
  2. Per CT: 500 views each, views 0000-0499.
  3. Pixel format on a sample: inputs 448x448 raw intensities, labels 448x448 uint32,
     only bits 1-30 used (bits 1-10 sacrum, 11-20 left hip, 21-30 right hip;
     confirmed on the Kaggle copy 2027-01-01: bit 0 is never set).
  4. Overlap: share of bone pixels that carry two or more fragment bits
     (the reason the task is hard), on the same sample.
  5. Official comparison: reads only the file list of the official train.zip from
     Zenodo (HTTP range requests, no 35 GB download), then compares every file name
     and byte size, and the CRC-32 of a random sample of files (or all with --full).
Writes /kaggle/working/pengwin_copy_check.json.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import zlib

import numpy as np

ZENODO_URL = "https://zenodo.org/records/10913196/files/train.zip?download=1"
NAME_RE = re.compile(r"^(\d{3})_(\d{4})\.tif$")


def find_tifs(root):
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".tif"):
                out.append(os.path.join(d, f))
    return out


def _parts(path, root=None):
    # Only look below the dataset root: on Kaggle the root itself is under /kaggle/input/,
    # so the word "input" in the root must not decide the side (bug fixed 2027-01-01).
    if root:
        path = os.path.relpath(path, root)
    return path.replace("\\", "/").split("/")


def side_of(path, root=None):
    parts = _parts(path, root)
    # the LAST input/output folder in the path decides the side
    for p in reversed(parts[:-1]):
        if p in ("input", "output"):
            return p
    return "other"


def rel_key(path, root=None):
    """'input/001_0000.tif' style key: side + file name, so extra or missing subfolders
    (for example 'images/x-ray/') between the copies do not matter."""
    return side_of(path, root) + "/" + os.path.basename(path)


def crc32_file(path, chunk=1 << 20):
    c = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/input/datasets/anaklusm0s/xray-pengwin")
    ap.add_argument("--sample", type=int, default=400, help="images read for pixel checks")
    ap.add_argument("--crc-sample", type=int, default=2000, help="files CRC-checked against Zenodo")
    ap.add_argument("--full", action="store_true", help="CRC-check every file (slow, ~80 GB read)")
    ap.add_argument("--no-official", action="store_true", help="skip the Zenodo comparison")
    ap.add_argument("--out", default="/kaggle/working/pengwin_copy_check.json")
    a = ap.parse_args()
    random.seed(2027)
    rep = {"root": a.root, "checks": []}

    def say(status, msg, **kw):
        print(f"[{status}] {msg}")
        rep["checks"].append({"status": status, "msg": msg, **kw})

    tifs = find_tifs(a.root)
    tops = collections.Counter(os.path.relpath(p, a.root).split(os.sep)[0] for p in tifs)
    say("INFO", f"{len(tifs)} .tif files; by top folder: {dict(tops)}")

    train = [p for p in tifs if "train" in _parts(p, a.root)[:-1]]
    by_side = collections.defaultdict(dict)
    bad_names, dups = [], []
    for p in train:
        s = side_of(p, a.root)
        name = os.path.basename(p)
        if not NAME_RE.match(name):
            bad_names.append(p)
        if name in by_side[s]:
            dups.append(name)
        by_side[s][name] = p
    if dups:
        say("FAIL", f"{len(dups)} duplicate file names on one side", examples=dups[:5])
    n_in, n_out = len(by_side["input"]), len(by_side["output"])
    say("PASS" if (n_in, n_out) == (50000, 50000) else "FAIL",
        f"train inputs {n_in}, labels {n_out} (expected 50,000 each)")
    if bad_names:
        say("FAIL", f"{len(bad_names)} file names do not match NNN_VVVV.tif", examples=bad_names[:5])
    miss_lab = sorted(set(by_side["input"]) - set(by_side["output"]))
    miss_in = sorted(set(by_side["output"]) - set(by_side["input"]))
    say("PASS" if not (miss_lab or miss_in) else "FAIL",
        f"inputs without label {len(miss_lab)}, labels without input {len(miss_in)}",
        examples=(miss_lab + miss_in)[:5])

    per_ct = collections.defaultdict(set)
    for name in by_side["input"]:
        m = NAME_RE.match(name)
        if m:
            per_ct[m.group(1)].add(int(m.group(2)))
    cts = sorted(per_ct)
    short = {c: len(v) for c, v in per_ct.items() if v != set(range(500))}
    say("PASS" if len(cts) == 100 and not short else "FAIL",
        f"{len(cts)} CTs (expected 100); CTs without views 0000-0499: {len(short)}",
        ct_ids=cts, incomplete=short)
    rep["ct_ids"] = cts

    # pixel checks on a sample
    try:
        import tifffile
    except ImportError:
        say("FAIL", "tifffile not installed: run  pip install tifffile")
        tifffile = None
    paired = sorted(set(by_side["input"]) & set(by_side["output"]))
    if tifffile and not paired:
        say("FAIL", "no input/label pairs found, pixel checks skipped")
    if tifffile and paired:
        names = random.sample(paired, min(a.sample, len(paired)))
        shapes_in, dt_in, shapes_out, dt_out = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        high_bits, bits_used = 0, np.zeros(32, dtype=np.int64)
        bone_px = overlap_px = 0
        frag_counts = []
        vmin, vmax = np.inf, -np.inf
        for name in names:
            x = tifffile.imread(by_side["input"][name])
            y = tifffile.imread(by_side["output"][name])
            shapes_in[x.shape] += 1; dt_in[str(x.dtype)] += 1
            shapes_out[y.shape] += 1; dt_out[str(y.dtype)] += 1
            vmin, vmax = min(vmin, float(x.min())), max(vmax, float(x.max()))
            y = y.astype(np.uint32)
            bits = np.unpackbits(y.astype("<u4").view(np.uint8).reshape(y.shape + (4,)),
                                 axis=-1, bitorder="little").reshape(-1, 32)
            used = bits.any(axis=0)
            bits_used += used
            if used[0] or used[31]:
                high_bits += 1
            frag_counts.append(int(used.sum()))
            pc = bits.sum(axis=1)
            bone_px += int((pc >= 1).sum()); overlap_px += int((pc >= 2).sum())
        ok_fmt = (set(shapes_in) == {(448, 448)} and set(shapes_out) == {(448, 448)}
                  and set(dt_out) <= {"uint32", "int32"})
        say("PASS" if ok_fmt else "FAIL",
            f"sample of {len(names)}: input shapes {dict(shapes_in)}, dtypes {dict(dt_in)}; "
            f"label shapes {dict(shapes_out)}, dtypes {dict(dt_out)}")
        say("INFO", f"input raw intensity range on sample: {vmin:.4g} to {vmax:.4g}")
        say("PASS" if high_bits == 0 else "FAIL",
            f"labels using bit 0 or bit 31 (should be none; fragments use bits 1-10 sacrum, 11-20 left hip, 21-30 right hip): {high_bits}")
        say("INFO", "label bits used (count of sampled images per bit, bit 0 first): "
            + ", ".join(str(int(v)) for v in bits_used))
        say("INFO", f"fragments per image: median {np.median(frag_counts):.0f}, max {max(frag_counts)}")
        share = overlap_px / max(bone_px, 1)
        say("INFO", f"bone pixels with two or more fragment bits (overlap): {share:.1%}",
            overlap_share=share)

    # official comparison
    if not a.no_official:
        try:
            from remotezip import RemoteZip
            with RemoteZip(ZENODO_URL) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                off, member = {}, {}
                for i in infos:
                    if i.filename.lower().endswith(".tif"):
                        off[rel_key(i.filename)] = (i.file_size, i.CRC)
                        member[rel_key(i.filename)] = i.filename
                say("INFO", f"official train.zip lists {len(infos)} files, {len(off)} .tif")
                kag = {}
                for s in ("input", "output"):
                    for name, p in by_side[s].items():
                        kag[rel_key(p, a.root)] = p
                only_off = sorted(set(off) - set(kag))
                only_kag = sorted(set(kag) - set(off))
                say("PASS" if not only_off and not only_kag else "FAIL",
                    f"names: in official only {len(only_off)}, in Kaggle only {len(only_kag)}",
                    examples=(only_off[:3] + only_kag[:3]))
                common = sorted(set(off) & set(kag))
                size_bad = [k for k in common if os.path.getsize(kag[k]) != off[k][0]]
                say("PASS" if not size_bad else "FAIL",
                    f"byte sizes differing from official: {len(size_bad)} of {len(common)}",
                    examples=size_bad[:5])
                pick = common if a.full else random.sample(common, min(a.crc_sample, len(common)))
                crc_bad = [k for k in pick if crc32_file(kag[k]) != off[k][1]]
                say("PASS" if not crc_bad else "FAIL",
                    f"CRC-32 differing from official: {len(crc_bad)} of {len(pick)} checked",
                    examples=crc_bad[:5])
                # if bytes differ, compare pixels: reads only those few members from Zenodo
                if crc_bad and tifffile:
                    import io
                    same = 0
                    look = crc_bad[:20]
                    for k in look:
                        o = tifffile.imread(io.BytesIO(z.read(member[k])))
                        same += int(np.array_equal(o, tifffile.imread(kag[k])))
                    say("PASS" if same == len(look) else "FAIL",
                        f"of {len(look)} files with different bytes, pixels identical in {same}"
                        " (identical pixels = re-saved copy, data unchanged)")
        except Exception as e:  # network off, Zenodo refuses ranges, etc.
            say("FAIL", f"official comparison could not run: {type(e).__name__}: {e}. "
                "Turn Internet on in the notebook settings and pip install remotezip")

    n_fail = sum(c["status"] == "FAIL" for c in rep["checks"])
    verdict = "COPY VERIFIED" if n_fail == 0 else f"{n_fail} CHECK(S) FAILED"
    print("\n==== " + verdict + " ====")
    rep["verdict"] = verdict
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print("report:", a.out)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
