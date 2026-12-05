"""Unit tests of the Weak-Spot-Targeted Fracture Network (src/femurseg/wstnet.py, Analysis/16). CPU, no downloads.

    python -m pytest tests/test_wstnet.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("timm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from femurseg import wstnet as WN  # noqa: E402
from femurseg.nets import build_net, make_loss, parse_net, postprocess  # noqa: E402

ARCH = "convnext_tiny"
H, W, WINDOW, ZIN = 256, 192, 128, 64


def build(variant="full"):
    torch.manual_seed(0)
    spec = parse_net(f"wst:{ARCH}:{variant}")
    return spec, build_net(spec, pretrained=False, zoom_window=WINDOW, zoom_input=ZIN)


def batch(b=2):
    x = torch.randn(b, 3, H, W)
    gt = torch.zeros(b, 1, H, W)
    gt[0, :, 100:140, 80:120] = 1          # femur 0 fractured, femur 1 healthy
    y = torch.tensor([1, 0])
    return x, gt, y


def test_variants_and_parse():
    assert set(WN.VARIANTS) == {"full", "nogeom", "nozoom", "nosmooth", "nogate"}
    assert all(WN.parse_variant("full").values())
    for v, off in (("nogeom", "geom"), ("nozoom", "zoom"), ("nosmooth", "smooth"), ("nogate", "gate")):
        cfg = WN.parse_variant(v)
        assert not cfg[off] and sum(cfg.values()) == 3
    assert parse_net("wst:convnext_tiny:full").kind == "wst" and parse_net("wst:convnext_tiny:full").has_mask
    with pytest.raises(ValueError):
        parse_net("wst:convnext_tiny:nothing")


def test_soft_targets_within_location():
    t = WN.soft_targets(torch.tensor([0, 1, 2, 3, 4, 5]), 0.1)
    assert torch.allclose(t.sum(1), torch.ones(6))
    assert t[0, 0] == 1 and t[5, 5] == 1                    # healthy and subtrochanteric stay hard
    assert torch.isclose(t[1, 1], torch.tensor(0.9)) and torch.isclose(t[1, 2], torch.tensor(0.1))
    assert torch.isclose(t[4, 3], torch.tensor(0.1)) and t[4, 1] == 0 and t[4, 0] == 0
    assert torch.equal(WN.soft_targets(torch.tensor([1, 3]), 0.0), torch.nn.functional.one_hot(torch.tensor([1, 3]), 6).float())


def test_gated_score():
    s = WN.gated_score(torch.tensor([0.9, 0.9, 0.0]), torch.tensor([0.0, 100.0, 100.0]), 100.0)
    assert s[0] == 0 and torch.isclose(s[1], torch.tensor((0.9 * 0.5) ** 0.5)) and s[2] == 0
    assert WN.a50_from_masks([np.zeros((4, 4)), np.ones((4, 4)), np.pad(np.ones((2, 2)), 1)]) == 10.0
    assert WN.a50_from_masks([np.zeros((4, 4))]) == 1.0


def test_forward_loss_and_gradients_reach_every_module():
    spec, net = build("full")
    net.train()
    x, gt, y = batch()
    out = net(x, gt=gt, tf_prob=1.0)
    assert out["seg"].shape == (2, 1, H, W) and out["cls"].shape == (2, 6) and out["geom"].shape == (2, 8)
    assert torch.allclose(out["cls"].exp().sum(1), torch.ones(2), atol=1e-5)
    # teacher forcing: the crop of femur 0 is centred on the released mask (up to the jitter)
    assert abs(float(out["centre"][0, 0]) - 120) <= WN.JITTER + 1 and abs(float(out["centre"][0, 1]) - 100) <= WN.JITTER + 1
    loss_fn = make_loss(spec)
    loss, parts = loss_fn(out, (gt[:, 0] > 0).long(), y)
    assert {"ce_whole", "ce_zoom", "seg_bce", "seg_dice"} <= set(parts) and torch.isfinite(loss)
    loss.backward()
    for name in ("fc_whole.weight", "fc_zoom.weight", "geom_embed.0.weight", "region_norm.16.weight"):
        g = dict(net.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in net.named_parameters() if n.startswith("zoom."))
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in net.named_parameters() if n.startswith("unet.decoder"))


def test_averaging_is_fixed_equal():
    _, net = build("full")
    net.eval()
    with torch.no_grad():
        out = net(batch()[0])
    p = 0.5 * torch.softmax(out["cls_whole"], 1) + 0.5 * torch.softmax(out["cls_zoom"], 1)
    assert torch.allclose(out["cls"].exp(), p, atol=1e-6)


def test_postprocess_gate_and_members():
    spec, net = build("full")
    net.eval()
    net.a50.fill_(500.0)
    with torch.no_grad():
        out = net(batch()[0])
        pp = postprocess(spec, out)
    p = torch.softmax(out["cls"].float(), 1)
    expect = ((1 - p[:, 0]) * out["area"] / (out["area"] + 500.0)).sqrt()
    assert torch.allclose(pp["score"], expect, atol=1e-6)
    assert torch.allclose(pp["conf"].sum(1), pp["score"], atol=1e-5)
    assert pp["fmap"].shape == (2, H, W) and "p_whole" in pp and "p_zoom" in pp
    # an empty mask cannot give a high score, however sure the heads are
    out2 = dict(out, area=torch.zeros(2))
    assert torch.all(postprocess(spec, out2)["score"] == 0)
    spec_ng, net_ng = build("nogate")
    net_ng.eval()
    with torch.no_grad():
        o = net_ng(batch()[0])
    assert torch.allclose(postprocess(spec_ng, o)["score"], 1 - torch.softmax(o["cls"], 1)[:, 0], atol=1e-6)


def test_nozoom_and_nogeom():
    spec, net = build("nozoom")
    assert not hasattr(net, "zoom")
    net.eval()
    with torch.no_grad():
        out = net(batch()[0])
    assert "cls_zoom" not in out and torch.allclose(out["cls"], torch.log_softmax(out["cls_whole"], 1), atol=1e-6)
    loss, parts = make_loss(spec)(out, torch.zeros(2, H, W, dtype=torch.long), torch.tensor([0, 0]))
    assert "ce_zoom" not in parts
    _, net_g = build("nogeom")
    assert not hasattr(net_g, "geom_embed")


def test_a50_is_saved_with_the_weights():
    _, net = build("full")
    net.a50.fill_(1234.0)
    sd = net.state_dict()
    assert float(sd["a50"]) == 1234.0
    _, other = build("full")
    other.load_state_dict(sd)
    assert float(other.a50) == 1234.0


def test_half_precision_forward():
    """Prediction runs under fp16 autocast on GPU; the whole model in half precision must also run (the YOLO run of
    2026-12-04 lost its predictions to a float/half mismatch)."""
    spec, net = build("full")
    net.eval()
    x = batch()[0]
    with torch.no_grad():
        ref = postprocess(spec, net(x))
        net.half()
        pp = postprocess(spec, net(x.half()))
    assert torch.isfinite(pp["score"]).all() and pp["conf"].shape == (2, 5)
    assert torch.allclose(pp["p_whole"], ref["p_whole"], atol=5e-2)


def test_normalize_augmented():
    from femurseg.torchdata import normalize, normalize_augmented

    x = torch.randint(0, 256, (3, 1, 32, 24), dtype=torch.uint8)
    assert torch.allclose(normalize_augmented(x, "cpu", p=0.0), normalize(x, "cpu"), atol=1e-6)
    y = normalize_augmented(x, "cpu", p=1.0)
    assert y.shape == (3, 3, 32, 24) and torch.isfinite(y).all() and not torch.allclose(y, normalize(x, "cpu"))
