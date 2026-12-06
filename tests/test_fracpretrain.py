"""Unit tests of the fracture pretraining stage (src/femurseg/fracpretrain.py, Analysis/19), on a small fake copy of
the GRAZPEDWRI-DX layout (zips with images/, yolov5/labels/, yolov5/meta.yaml and dataset.csv)."""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import fracpretrain as FP  # noqa: E402

META = "names: ['boneanomaly', 'bonelesion', 'foreignbody', 'fracture', 'metal', 'periostealreaction', " \
       "'pronatorsign', 'softtissue', 'text']\nnc: 9\n"


def png16(h: int, w: int, seed: int) -> bytes:
    import cv2

    rng = np.random.default_rng(seed)
    img = (rng.random((h, w)) * 4000 + 1000).astype(np.uint16)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def make_source(folder: Path, n: int = 12, voc: bool = False) -> Path:
    """n portrait 16-bit x-rays; even ones have a fracture box (class 3) in the upper half, every third has metal."""
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "images_part1.zip", "w") as z:
        for i in range(n):
            z.writestr(f"images/{i:04d}_0{i % 2}_PA.png", png16(200, 120, i))
    with zipfile.ZipFile(folder / ("pascalvoc.zip" if voc else "yolov5.zip"), "w") as z:
        if not voc:
            z.writestr("yolov5/meta.yaml", META)
        for i in range(n):
            lines = []
            if i % 2 == 0:
                lines.append("3 0.5 0.25 0.4 0.2" if not voc else ("fracture", 36, 30, 84, 70))
            if i % 3 == 0:
                lines.append("4 0.5 0.8 0.2 0.1" if not voc else ("metal", 48, 150, 72, 170))
            lines.append("8 0.1 0.05 0.1 0.05" if not voc else ("text", 6, 5, 18, 15))
            if voc:
                objs = "".join(f"<object><name>{a}</name><bndbox><xmin>{b}</xmin><ymin>{c}</ymin><xmax>{d}</xmax>"
                               f"<ymax>{e}</ymax></bndbox></object>" for a, b, c, d, e in lines)
                z.writestr(f"pascalvoc/{i:04d}_0{i % 2}_PA.xml",
                           f"<annotation><size><width>120</width><height>200</height></size>{objs}</annotation>")
            else:
                z.writestr(f"yolov5/labels/{i:04d}_0{i % 2}_PA.txt", "\n".join(lines))
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["patient_id", "filestem"])
    for i in range(n):
        w.writerow([f"p{i // 2}", f"{i:04d}_0{i % 2}_PA"])
    (folder / "dataset.csv").write_text(buf.getvalue())
    (folder / "supervisely.zip").write_bytes(b"not read")  # skipped by name
    return folder


def test_parse_names_list_and_mapping():
    assert FP.parse_names(META) == FP.YOLO_NAMES
    assert FP.parse_names("path: x\nnames:\n  0: a\n  1: fracture\nnc: 2\n") == ["a", "fracture"]


def test_letterbox_keeps_shape_and_moves_boxes():
    img = np.full((200, 100), 255, np.uint8)
    out, geo = FP.letterbox(img, (640, 512))
    assert out.shape == (640, 512)
    _, py, px, nh, nw = geo
    assert nh == 640 and nw == 320 and py == 0 and px == 96          # tall image: padded left and right
    assert out[:, :px].max() == 0 and out[:, px + 1:px + nw - 1].min() == 255
    x0, y0, x1, y1 = FP.box_to_pixels((0.0, 0.0, 1.0, 0.5), geo)
    assert (x0, y0, x1, y1) == (96, 0, 416, 320)
    m = FP.box_mask([(x0, y0, x1, y1)], (640, 512))
    assert m.sum() == 320 * 320


def test_to_uint8_windows_16_bit():
    img = np.linspace(0, 65535, 10000).reshape(100, 100).astype(np.uint16)
    out = FP.to_uint8(img)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255


@pytest.mark.parametrize("voc", [False, True])
def test_prepare_reads_images_labels_and_patients(tmp_path, voc):
    src = make_source(tmp_path / "src", voc=voc)
    s = FP.prepare(str(src), tmp_path / "prep", threads=2)
    assert s["images"] == 12 and s["labelled"] == 12
    assert s["label_source"] == ("voc" if voc else "yolo")
    assert s["findings"]["fracture"] == 6 and s["findings"]["metal"] == 4 and s["fracture_boxes"] == 6
    assert s["patients_known"] == 12 and sum(s["split"].values()) == 12
    assert "supervisely.zip" not in [f["name"] for f in s["files"]]
    rows = FP.read_index(tmp_path / "prep")
    byp = {}
    for r in rows:  # both x-rays of a patient fall in the same split
        byp.setdefault(int(r["stem"][:4]) // 2, set()).add(r["split"])
    assert all(len(v) == 1 for v in byp.values())
    r0 = next(r for r in rows if r["stem"].startswith("0000"))
    (x0, y0, x1, y1), = json.loads(r0["fracture_boxes"])
    assert 0 < x0 < x1 <= 512 and 0 <= y0 < y1 <= 640 and y1 < 320  # upper half of the image
    assert FP.prepare(str(src), tmp_path / "prep") == s  # second call reads the summary back


def test_prepare_refuses_unlabelled_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with zipfile.ZipFile(src / "images.zip", "w") as z:
        z.writestr("images/a.png", png16(50, 40, 0))
    with pytest.raises(RuntimeError, match="have labels"):
        FP.prepare(str(src), tmp_path / "prep")


def test_dataset_item(tmp_path):
    src = make_source(tmp_path / "src")
    FP.prepare(str(src), tmp_path / "prep")
    rows = FP.read_index(tmp_path / "prep")
    ds = FP.FracturePretrainDataset(tmp_path / "prep", rows, augment=False)
    x, m, y = ds[0]
    assert tuple(x.shape) == (1, FP.PRE_H, FP.PRE_W) and tuple(m.shape) == (FP.PRE_H, FP.PRE_W)
    assert y.shape == (6,) and float(y[0]) == 1.0 and int(m.sum()) > 0
    x, m, y = FP.FracturePretrainDataset(tmp_path / "prep", rows, augment=True, seed=1)[1]
    assert float(y[0]) == 0.0 and int(m.sum()) == 0


def test_pretrain_then_init_keeps_everything_but_the_last_class_layer(tmp_path):
    import torch

    from femurseg.nets import build_net, parse_net

    src = make_source(tmp_path / "src", n=8)
    FP.prepare(str(src), tmp_path / "prep")
    net = "m0:convnext_tiny.fb_in22k_ft_in1k"
    meta = FP.pretrain(net, tmp_path / "prep", tmp_path / "w.pt", tmp_path / "rec", epochs=1, batch=2, workers=0,
                       device="cpu", amp=False, pretrained=False, max_steps=2)
    assert meta["final"]["epoch"] == 1 and np.isfinite(meta["final"]["loss"])
    assert (tmp_path / "rec" / "pretrain_curve.csv").exists() and (tmp_path / "w.pt").exists()
    saved = torch.load(tmp_path / "w.pt", map_location="cpu", weights_only=True)
    model = build_net(parse_net(net), pretrained=False)
    fc_before = model.state_dict()["body.classification_head.fc.weight"].clone()
    info = FP.init_from(model, tmp_path / "w.pt")
    st = model.state_dict()
    assert sorted(info["fresh_tensors"]) == ["body.classification_head.fc.bias", "body.classification_head.fc.weight"]
    assert torch.equal(st["body.classification_head.fc.weight"], fc_before)
    enc = next(k for k in saved if k.startswith("body.encoder.") and saved[k].ndim == 4)
    dec = next(k for k in saved if k.startswith("body.decoder.") and saved[k].ndim == 4)
    assert torch.equal(st[enc], saved[enc]) and torch.equal(st[dec], saved[dec])


def test_init_refuses_weights_of_another_network(tmp_path):
    import torch

    from femurseg.nets import build_net, parse_net

    torch.save({"body.encoder.stem.weight": torch.zeros(3)}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        FP.init_from(build_net(parse_net("m0:convnext_tiny.fb_in22k_ft_in1k"), pretrained=False), tmp_path / "bad.pt")
