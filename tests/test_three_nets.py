"""Unit tests of the three models of Analysis/17 section 9: the DINOv3 ConvNeXt U-Net (m0 with DINOv3 weights), the
RAD-DINO U-Net (src/femurseg/vitunet.py) and the Peer-Distilled Fracture Network (src/femurseg/pdnet.py).
CPU, no downloads (random weights).

    python -m pytest tests/test_three_nets.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("timm")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from femurseg import pdnet as PD  # noqa: E402
from femurseg import vitunet as VU  # noqa: E402
from femurseg.nets import build_net, make_loss, param_groups, parse_net, postprocess  # noqa: E402

H, W = 128, 96


def batch(b=2):
    torch.manual_seed(1)
    x = torch.randn(b, 3, H, W)
    m = torch.zeros(b, H, W, dtype=torch.long)
    m[0, 40:70, 30:60] = 1
    return x, m, torch.tensor([3, 0])


def grads_reach(model, prefix):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if n.startswith(prefix))


def test_parse():
    assert parse_net("vit:rad-dino").kind == "vit" and parse_net("vit:rad-dino").has_mask
    s = parse_net("pdn:convnext_tiny.dinov3_lvd1689m:mit_b2")
    assert (s.kind, s.arch, s.encoder, s.has_mask) == ("pdn", "convnext_tiny.dinov3_lvd1689m", "mit_b2", True)
    assert s.text == "pdn:convnext_tiny.dinov3_lvd1689m:mit_b2"
    for bad in ("vit:dinov9", "pdn:convnext_tiny:resnet34"):
        with pytest.raises(ValueError):
            parse_net(bad)


def test_dinov3_convnext_unet_builds():
    """Model 1 is the ConvNeXt U-Net with another timm weight tag: same layers, same outputs."""
    a = build_net(parse_net("m0:convnext_tiny.dinov3_lvd1689m"), pretrained=False)
    b = build_net(parse_net("m0:convnext_tiny.fb_in22k_ft_in1k"), pretrained=False)
    assert [tuple(p.shape) for p in a.parameters()] == [tuple(p.shape) for p in b.parameters()]
    out = a.eval()(batch()[0])
    assert out["seg"].shape == (2, 1, H, W) and out["cls"].shape == (2, 6)


def test_vitunet_forward_loss_grads_and_lr_groups():
    spec = parse_net("vit:tiny")
    net = build_net(spec, pretrained=False)
    net.train()
    x, m, y = batch()
    out = net(x)
    assert out["seg"].shape == (2, 1, H, W) and out["cls"].shape == (2, 6)
    loss, parts = make_loss(spec)(out, m, y)
    assert {"ce", "seg_bce", "seg_dice"} <= set(parts) and torch.isfinite(loss)
    loss.backward()
    for prefix in ("vit.", "pyr1.", "pyr4.", "up0.", "stem.", "seg_head.", "fc."):
        assert grads_reach(net, prefix), prefix
    groups = param_groups(net, 0.05, lr=2e-4)
    vit_ids = {id(p) for p in net.vit.parameters()}
    for g in groups:
        ids = {id(p) for p in g["params"]}
        if ids & vit_ids:
            assert ids <= vit_ids and abs(g["lr"] - 2e-4 * VU.BACKBONE_LR_SCALE) < 1e-12
        else:
            assert "lr" not in g
    assert sum(len(g["params"]) for g in groups) == len([p for p in net.parameters() if p.requires_grad])
    pp = postprocess(spec, out)
    assert pp["fmap"].shape == (2, H, W) and torch.allclose(pp["score"], 1 - torch.softmax(out["cls"], 1)[:, 0])


def test_vitunet_input_not_multiple_of_14_and_normalisation():
    net = build_net(parse_net("vit:tiny"), pretrained=False).eval()
    x = torch.randn(1, 3, 130, 98)
    assert net(x)["seg"].shape == (1, 1, 130, 98)
    # an ImageNet-normalised image of constant grey .5307 reaches the ViT as zeros
    from femurseg.torchdata import IMAGENET_MEAN, IMAGENET_STD

    grey = torch.tensor([(VU.RAD_DINO_MEAN - mu) / sd for mu, sd in zip(IMAGENET_MEAN, IMAGENET_STD)]).view(1, 3, 1, 1)
    seen = {}
    net.vit.register_forward_pre_hook(lambda mod, args, kw: seen.update(v=kw["pixel_values"]), with_kwargs=True)
    net(grey.expand(1, 3, 28, 28).contiguous())
    assert seen["v"].abs().max() < 1e-5


def test_vitunet_full_size_builds_offline():
    """vit:rad-dino without pretrained weights is the full ViT-B/14 from RAD-DINO's config (no download), so saved
    weights load for the FracAtlas test."""
    net = build_net(parse_net("vit:rad-dino"), pretrained=False)
    c = net.vit.config
    assert (c.hidden_size, c.num_hidden_layers, c.patch_size) == (768, 12, 14) and net.taps == [3, 6, 9, 12]
    n = sum(p.numel() for p in net.vit.parameters())
    assert 85e6 < n < 88e6, n


def test_pdn_forward_loss_ramp_and_grads():
    spec = parse_net("pdn:convnext_atto:mit_b0")
    net = build_net(spec, pretrained=False)
    net.train()
    x, m, y = batch()
    loss_fn = make_loss(spec)
    out0 = net(x, kd=0.0)
    l0, p0 = loss_fn(out0, m, y)
    assert "kd_cls" not in p0 and p0["kd_weight"] == 0.0
    out1 = net(x, kd=1.0)
    l1, p1 = loss_fn(out1, m, y)
    assert {"ce", "seg_bce", "seg_dice", "peer_ce", "peer_seg", "kd_cls", "kd_mask"} <= set(p1)
    assert p1["kd_cls"] >= 0 and p1["kd_mask"] >= -1e-6
    l1.backward()
    assert grads_reach(net, "main.") and grads_reach(net, "peer.")
    assert out1["seg_peer"].shape == (2, 1, H, W) and out1["cls_peer"].shape == (2, 6)


def test_pdn_distillation_terms():
    # identical predictions -> zero distillation; the teacher side carries no gradient
    a = torch.randn(4, 6, requires_grad=True)
    assert PD._kd_class(a, a.detach().clone(), 2.0).abs() < 1e-6
    s = torch.randn(2, 1, 8, 8, requires_grad=True)
    t = torch.randn(2, 1, 8, 8, requires_grad=True)
    assert PD._kd_mask(s, s.detach().clone(), 2.0).abs() < 1e-5
    PD._kd_mask(s, t, 2.0).backward()
    assert t.grad is None and s.grad is not None


def test_pdn_postprocess_uses_main_only():
    spec = parse_net("pdn:convnext_atto:mit_b0")
    net = build_net(spec, pretrained=False).eval()
    with torch.no_grad():
        out = net(batch()[0])
        pp = postprocess(spec, out)
        main = net.main(batch()[0])
    p = torch.softmax(main["cls"], 1)
    assert torch.allclose(pp["score"], 1 - p[:, 0], atol=1e-6)
    assert torch.allclose(pp["fmap"], torch.sigmoid(main["seg"][:, 0]), atol=1e-6)
    assert torch.allclose(pp["p_pair"], 0.5 * (p + torch.softmax(out["cls_peer"], 1)), atol=1e-6)


@pytest.mark.parametrize("net_text", ["vit:tiny", "pdn:convnext_atto:mit_b0"])
def test_half_precision_forward(net_text):
    """Prediction runs under fp16 autocast on GPU; the whole model in half precision must also run."""
    spec = parse_net(net_text)
    net = build_net(spec, pretrained=False).eval()
    x = batch()[0]
    with torch.no_grad():
        ref = postprocess(spec, net(x))
        net.half()
        pp = postprocess(spec, net(x.half()))
    assert torch.isfinite(pp["score"]).all() and pp["conf"].shape == (2, 5)
    assert torch.allclose(pp["score"].float(), ref["score"], atol=5e-2)
