"""Unit tests of the Fracture-Aware Multi-Task YOLO (src/femurseg/fracyolo.py, scripts/train_fracyolo.py).
CPU, no downloads (models are built from the Ultralytics yaml, untrained).

    python -m pytest tests/test_fracyolo.py -q
"""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
import torch.nn.functional as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from femurseg import fracyolo as FY  # noqa: E402


def build(variant="full"):
    from ultralytics.cfg import get_cfg

    torch.manual_seed(0)
    m = FY.FracYOLOSeg("yolov8n-seg.yaml", nc=5, verbose=False, variant=variant)
    m.args = get_cfg(overrides={"mask_ratio": 2})
    return m


def fake_batch(b=2, h=128, w=160, ratio=2):
    img = torch.rand(b, 3, h, w)
    masks = torch.zeros(b, h // ratio, w // ratio)
    masks[0, 10:20, 10:20] = 1          # image 0: neck low grade, at (0.3, 0.3)
    masks[0, 30:50, 45:65] = 2          # image 0: subtrochanteric
    return {"img": img, "batch_idx": torch.tensor([0.0, 0.0]), "cls": torch.tensor([[0.0], [4.0]]),
            "bboxes": torch.tensor([[0.3, 0.25, 0.15, 0.2], [0.7, 0.6, 0.3, 0.35]]), "masks": masks}


def test_variants():
    assert FY.modules_on("full") == {"head": True, "attn": True, "proto": True, "aug": True}
    assert not FY.modules_on("nohead")["head"] and not FY.modules_on("noaug")["aug"]
    with pytest.raises(ValueError):
        FY.modules_on("nothing")
    m = build("nohead")
    assert m.frac_head is None and m.frac_attn is not None
    m = build("noproto")
    assert type(m.model[-1].proto).__name__ == "Proto"


def test_deform_conv_equals_conv_with_zero_offsets_and_shifts():
    torch.manual_seed(1)
    x, w, b = torch.randn(2, 4, 7, 9), torch.randn(5, 4, 3, 3), torch.randn(5)
    assert torch.allclose(FY.deform_conv3x3(x, torch.zeros(2, 18, 7, 9), w, b), F.conv2d(x, w, b, padding=1), atol=1e-5)
    off = torch.zeros(2, 18, 7, 9)
    off[:, 1::2] = 1.0  # every tap one pixel to the right = conv of the input shifted left (away from the left edge)
    ref = F.conv2d(F.pad(x[..., 1:], (0, 1)), w, b, padding=1)
    assert torch.allclose(FY.deform_conv3x3(x, off, w, b)[..., 1:], ref[..., 1:], atol=1e-5)


def test_new_layers_start_as_no_change():
    """Module 3 (gamma = 0) and module 4 (zero last conv) start as the plain model: same detection outputs as Ultralytics'
    model with the same weights, and prototypes = bilinear x2 of the plain prototypes."""
    from ultralytics.nn.tasks import SegmentationModel

    torch.manual_seed(0)
    plain = SegmentationModel("yolov8n-seg.yaml", nc=5, verbose=False).eval()
    ours = build("full").eval()
    missing = ours.load_state_dict(plain.state_dict(), strict=False)
    assert not missing.unexpected_keys
    assert all(k.startswith(("frac_", "model.22.proto.refine")) for k in missing.missing_keys), missing.missing_keys
    x = torch.rand(1, 3, 128, 160)
    with torch.no_grad():
        (det_p, proto_p), _ = plain(x)
        (det_o, proto_o), _ = ours(x)
    assert torch.allclose(det_p, det_o, atol=1e-4)
    assert proto_o.shape[-2:] == (2 * proto_p.shape[-2], 2 * proto_p.shape[-1])
    up = F.interpolate(proto_p, scale_factor=2.0, mode="bilinear", align_corners=False)
    assert torch.allclose(up, proto_o, atol=1e-4)


def test_loss_items_and_gradients_reach_every_module():
    m = build("full").train()
    loss, items = m.loss(fake_batch())
    assert loss.shape == (7,) and torch.isfinite(loss).all()
    assert {"head_loss", "attn_loss", "seg_loss", "box_loss"} <= set(items)
    loss.sum().backward()
    assert m.frac_attn["15"].gamma.grad is not None and m.frac_attn["15"].gamma.grad.abs() > 0
    assert m.frac_head.dcn_weight.grad.abs().sum() > 0 and m.frac_head.offset.weight.grad is not None
    assert m.frac_head.cls[-1].weight.grad.abs().sum() > 0 and m.frac_head.presence.weight.grad.abs().sum() > 0
    assert m.model[-1].proto.refine[1].weight.grad.abs().sum() > 0
    assert m._frac_out is None  # cleared after the loss, so the model can be copied and saved


def test_loss_without_fractures_keeps_graph():
    m = build("full").train()
    b = fake_batch()
    b["batch_idx"], b["cls"], b["bboxes"] = torch.zeros(0), torch.zeros(0, 1), torch.zeros(0, 4)
    b["masks"].zero_()
    loss, items = m.loss(b)
    assert torch.isfinite(loss).all()
    loss.sum().backward()


def test_head_outputs_and_hierarchy():
    m = build("full").eval()
    with torch.no_grad():
        m(torch.rand(3, 3, 128, 160))
    p, h = m.head_outputs()
    assert p.shape == (3,) and h.shape == (3, 5)
    assert torch.allclose(h.sum(1), torch.ones(3), atol=1e-5) and ((p >= 0) & (p <= 1)).all()
    logits = torch.tensor([[5.0, -5.0, -5.0, 5.0, 0.0]])  # neck, high grade
    assert int(FY.hierarchy_probs(logits).argmax()) == 1
    copy.deepcopy(m)  # the stored outputs are not copied


def test_half_precision_forward():
    """Ultralytics' final validation (and fp16 prediction) runs the whole model in half precision without autocast:
    the head must accept it (the Kaggle run of 2026-12-04 crashed here) and give the same probabilities as float32."""
    m = build("full").eval()
    x = torch.rand(2, 3, 128, 160)
    with torch.no_grad():
        m(x)
        p32, h32 = m.head_outputs()
        m.half()
        (det, proto), _ = m(x.half())
        p16, h16 = m.head_outputs()
    assert det.dtype == torch.float16 and proto.dtype == torch.float16
    assert torch.allclose(p16, p32, atol=2e-2) and torch.allclose(h16, h32, atol=2e-2)


def test_box_masks():
    bm = FY.box_masks(torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.001, 0.001]]), 8, 8)
    assert bm[0].sum() == 16 and bm[0, 2:6, 2:6].all()
    assert bm[1].sum() == 1 and bm[1, 0, 0] == 1  # thinner than a cell: still its centre cell


def test_intensity_augment():
    random.seed(0)
    torch.manual_seed(0)
    x = torch.rand(4, 1, 64, 80).repeat(1, 3, 1, 1) * 0.8 + 0.1
    assert torch.equal(FY.intensity_augment(x, p=0.0), x)
    y = FY.intensity_augment(x, p=1.0)
    assert y.shape == x.shape and not torch.equal(y, x)
    assert torch.equal(y[:, 0], y[:, 1]) and torch.equal(y[:, 1], y[:, 2])
    for i in range(4):
        assert y[i].min() >= x[i].min() - 1e-5 and y[i].max() <= x[i].max() + 1e-5


def test_decision_rule():
    import train_fracyolo as T

    q, score, top = T.combine([0.1, 0.0, 0.6, 0.0, 0.0], 0.9, [0.7, 0.1, 0.1, 0.05, 0.05])
    assert np.allclose(q, [0.4, 0.05, 0.35, 0.025, 0.025]) and abs(score - 0.75) < 1e-9 and top == 1
    q, score, top = T.combine([0.1, 0.0, 0.6, 0.0, 0.0], None, None)  # no head: the article's rule
    assert abs(score - 0.6) < 1e-9 and top == 3
    rows = [{"head_p": 0.2, **{f"head_h_{c}": [0, 0, 0, 1, 0][c - 1] for c in range(1, 6)}, "yolo_score": 0.7,
             "yolo_top_cls6": 2.0, "score": 0.45, "top_cls6": 4}]
    assert T.as_rule(rows, "head")[0]["score"] == 0.2 and T.as_rule(rows, "head")[0]["top_cls6"] == 4
    assert T.as_rule(rows, "yolo")[0]["score"] == 0.7 and T.as_rule(rows, "yolo")[0]["top_cls6"] == 2


def test_own_flags_and_weight_search(tmp_path):
    import train_fracyolo as T

    own, rest = T.split_own(["--model", "m.pt", "--variant", "noaug", "--weights-from=N3_fracyolo", "--out", "o"])
    assert own == {"--variant": "noaug", "--weights-from": "N3_fracyolo", "--weights-root": "/kaggle/input"}
    assert rest == ["--model", "m.pt", "--out", "o"]
    # earlier version's output added as an input: <...>/work/N3_fracyolo/train/fold<k>/weights/last.pt
    out = tmp_path / "out" / "work" / "N3_fracyolo" / "train" / "fold2" / "weights"
    out.mkdir(parents=True)
    (out / "last.pt").write_bytes(b"x")
    other = tmp_path / "out" / "work" / "S01_yolov8s_seg_1024" / "train" / "fold2" / "weights"
    other.mkdir(parents=True)
    (other / "last.pt").write_bytes(b"y")
    assert T.find_fold_weights(tmp_path, "N3_fracyolo", 2) == out / "last.pt"
    # a dataset made from the weight files, in Kaggle's spelling
    ds = tmp_path / "ds" / "datasets" / "someone" / "n3-fracyolo" / "fold4" / "weights"
    ds.mkdir(parents=True)
    (ds / "last.pt").write_bytes(b"z")
    assert T.find_fold_weights(tmp_path / "ds", "N3_fracyolo", 4) == ds / "last.pt"
    with pytest.raises(FileNotFoundError):
        T.find_fold_weights(tmp_path, "N3_fracyolo", 0)
    (tmp_path / "ds" / "datasets" / "someone" / "n3-fracyolo" / "fold4.pt").write_bytes(b"w")
    with pytest.raises(FileNotFoundError):  # two candidate files for fold 4: refuse to guess
        T.find_fold_weights(tmp_path / "ds", "N3_fracyolo", 4)
