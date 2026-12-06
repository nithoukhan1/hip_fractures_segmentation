"""Unit tests of the Self-Distilled, Outline-Debiased ConvNeXt U-Net (src/femurseg/sdonet.py, Analysis/18).
CPU, no downloads (random weights).

    python -m pytest tests/test_sdonet.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("timm")
pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from femurseg import sdonet as SD  # noqa: E402
from femurseg.nets import build_net, make_loss, parse_net, postprocess  # noqa: E402

H, W = 128, 96


def batch(b=4):
    torch.manual_seed(2)
    x = torch.randn(b, 3, H, W)
    m = torch.zeros(b, H, W, dtype=torch.long)
    m[0, 40:70, 30:60] = 2
    m[1, 20:90, 20:70] = 4
    return x, m, torch.tensor([2, 4, 0, 1])


def test_parse_and_variants():
    s = parse_net("sdo:convnext_tiny.fb_in22k_ft_in1k:full")
    assert (s.kind, s.arch, s.variant, s.has_mask) == ("sdo", "convnext_tiny.fb_in22k_ft_in1k", "full", True)
    assert s.text == "sdo:convnext_tiny.fb_in22k_ft_in1k:full"
    assert SD.parse_variant("full") == {"self_distill": True, "outline_weight": True}
    assert SD.parse_variant("sd") == {"self_distill": True, "outline_weight": False}
    assert SD.parse_variant("ow") == {"self_distill": False, "outline_weight": True}
    with pytest.raises(ValueError):
        parse_net("sdo:convnext_atto:other")


def test_network_is_the_convnext_unet():
    a = build_net(parse_net("sdo:convnext_atto:full"), pretrained=False)
    b = build_net(parse_net("m0:convnext_atto"), pretrained=False)
    assert [(n, tuple(p.shape)) for n, p in a.named_parameters()] == [(n, tuple(p.shape)) for n, p in b.named_parameters()]
    b.load_state_dict(a.state_dict())  # saved weights of one load into the other
    a.eval(), b.eval()
    x = batch()[0]
    with torch.no_grad():
        pa, pb = postprocess(parse_net("sdo:convnext_atto:full"), a(x)), postprocess(parse_net("m0:convnext_atto"), b(x))
    for k in ("conf", "score", "top_cls6", "fmap"):
        assert torch.allclose(pa[k].float(), pb[k].float(), atol=1e-6), k


def test_loss_without_state_is_the_convnext_unet_loss():
    net = build_net(parse_net("m0:convnext_atto"), pretrained=False).eval()
    x, m, y = batch()
    with torch.no_grad():
        out = net(x)
    l1, p1 = make_loss(parse_net("sdo:convnext_atto:full"))(out, m, y)
    l2, p2 = make_loss(parse_net("m0:convnext_atto"))(out, m, y)
    assert torch.allclose(l1, l2, atol=1e-6) and set(p1) == set(p2)


def test_self_distilled_weighted_target_and_memory():
    cfg = SD.parse_variant("full")
    labels = [2, 4, 0, 1, 3]
    w = np.array([1.0, 2.0, 1.0, 1.0, 2.0])
    st = SD.SelfDistillState(labels, w, epochs=10, cfg=cfg, device="cpu")
    assert torch.equal(st.prev.argmax(1), torch.tensor(labels))           # starts as the one-hot labels
    st.set_epoch(5)
    assert abs(st.alpha - 0.8 * 5 / 10) < 1e-12
    prev = torch.softmax(torch.randn(5, 6), 1)
    st.prev = prev.clone()
    idx = torch.tensor([0, 1, 3])
    y = torch.tensor([labels[i] for i in idx])
    cls = torch.randn(3, 6, requires_grad=True)
    seg = torch.zeros(3, 1, 8, 8)
    loss_fn = SD.make_sdo_loss()
    _, parts = loss_fn({"cls": cls, "seg": seg}, torch.zeros(3, 8, 8, dtype=torch.long), y, idx=idx, state=st)
    t = (1 - st.alpha) * torch.nn.functional.one_hot(y, 6).float() + st.alpha * prev[idx]
    ce = -(t * torch.log_softmax(cls.detach(), 1)).sum(1)
    want = float((torch.tensor([1.0, 2.0, 1.0]) * ce).sum() / 4.0)
    assert abs(parts["sd_ce"] - want) < 1e-5 and abs(parts["w_mean"] - 4 / 3) < 1e-6
    assert torch.allclose(st.prev[idx], torch.softmax(cls.detach(), 1))  # memory updated for these femurs only
    assert torch.allclose(st.prev[[2, 4]], prev[[2, 4]])


def test_outline_only_variant_has_no_distillation():
    st = SD.SelfDistillState([1, 2], np.ones(2), epochs=60, cfg=SD.parse_variant("ow"), device="cpu")
    st.set_epoch(60)
    assert st.alpha == 0.0


def test_outline_features():
    m = np.zeros((100, 50), np.uint8)
    m[20:40, 10:20] = 3
    f = SD.outline_features(m)
    assert np.allclose(f, [np.log(0.2), np.log(200 / 5000), 29.5 / 100, abs(14.5 / 50 - 0.5)])
    assert SD.outline_features(np.zeros((10, 10))) is None


def test_outline_conflict_weights():
    rng = np.random.default_rng(0)
    masks, cls6, groups = [], [], []
    for i in range(120):
        c = [1, 2, 3, 4, 0, 5][i % 6]
        m = np.zeros((96, 64), np.uint8)
        if c:
            tall = c in (2, 4)
            conflict = i in (6, 7, 8, 9)            # a few femurs whose outline looks like the other grade
            h = (40 if tall else 12) if not conflict else (12 if tall else 40)
            h += int(rng.integers(-3, 4))
            top = 10 + int(rng.integers(0, 10))
            m[top:top + h, 20:40] = c
        masks.append(m), cls6.append(c), groups.append(str(i // 2))
    w, p_true, info = SD.outline_conflict_weights(masks, cls6, groups)
    cls6 = np.array(cls6)
    assert np.all(w[np.isin(cls6, [0, 5])] == 1.0) and np.all(np.isnan(p_true[np.isin(cls6, [0, 5])]))
    assert set(np.unique(w)) <= {1.0, 2.0}
    conflicted = [i for i in (6, 7, 8, 9) if cls6[i] in (1, 2, 3, 4)]
    assert all(w[i] == 2.0 for i in conflicted)
    assert info["12"]["n"] == 40 and info["34"]["n"] == 40 and info["12"]["conflicting"] >= 1
    assert abs(info["weight_mean"] - w.mean()) < 1e-4


def test_indexed_dataset():
    class Tiny:
        def __len__(self):
            return 3

        def __getitem__(self, i):
            return ("img", "mask", i * 10)

    ds = SD.IndexedDataset(Tiny())
    assert len(ds) == 3 and ds[2] == ("img", "mask", 20, 2)
