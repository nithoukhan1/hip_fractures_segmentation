"""Checks of the new encoders (Step 69, Analysis/41): src/femurseg/encoders.py (Swin-Base and MambaVision-Tiny) and
their hooks in nets.build_net (plain U-Net) and slg.build_slg (MaskGeo-Net). No downloads: networks are built without
weights. The MambaVision checks need the ``mambavision`` package (pip install mambavision==1.2.0 --no-deps, einops)
and are skipped without it.

Run with ``python tests/test_encoders.py`` or pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from femurseg import encoders as ENC  # noqa: E402
from femurseg import nets as N  # noqa: E402
from femurseg.slg import build_slg, make_slg_loss  # noqa: E402

SIZES = ((128, 96), (96, 160))  # (H, W): not whole windows, so the padding paths are used


def _have_mambavision() -> bool:
    try:
        import einops  # noqa: F401
        import importlib.util

        return importlib.util.find_spec("mambavision") is not None
    except ImportError:
        return False


ARCHES = [ENC.SWIN] + ([ENC.MAMBA] if _have_mambavision() else [])


def test_reference_scan_equals_the_recurrence():
    """selective_scan_ref against the Mamba recurrence written out step by step, with every option on."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    b, d, n, L = 2, 3, 4, 7
    u, delta, z = torch.randn(b, d, L), torch.randn(b, d, L), torch.randn(b, d, L)
    A, B, C = -torch.rand(d, n), torch.randn(b, n, L), torch.randn(b, n, L)
    D, bias = torch.randn(d), torch.randn(d)
    out, last = ENC.selective_scan_ref(u, delta, A, B, C, D, z, bias, True, return_last_state=True)
    dt = F.softplus(delta + bias[:, None])
    h = torch.zeros(b, d, n)
    want = torch.zeros(b, d, L)
    for t in range(L):
        h = torch.exp(dt[:, :, t, None] * A) * h + dt[:, :, t, None] * B[:, None, :, t] * u[:, :, t, None]
        want[:, :, t] = (h * C[:, None, :, t]).sum(-1) + D * u[:, :, t]
    want = want * F.silu(z)
    assert torch.allclose(out, want, atol=1e-5) and torch.allclose(last, h, atol=1e-5)
    half = ENC.selective_scan_ref(u.half(), delta, A, B, C)
    assert half.dtype == torch.float16  # computed in float32, returned in the input's type
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):  # mixed precision must not lower the scan's precision
        mixed = ENC.selective_scan_ref(u, delta, A, B, C, D, z, bias, True)
    assert mixed.dtype == torch.float32 and torch.allclose(mixed, want, atol=1e-5)


def test_names_route_only_the_new_encoders():
    assert ENC.is_new(ENC.SWIN) and ENC.is_new(ENC.MAMBA)
    assert not ENC.is_new("convnext_tiny.fb_in22k_ft_in1k") and not ENC.is_new("mit_b2")
    for net in (f"m0:{ENC.SWIN}", f"slg:{ENC.SWIN}:A3", f"m0:{ENC.MAMBA}", f"slg:{ENC.MAMBA}:A3"):
        assert N.parse_net(net).arch in (ENC.SWIN, ENC.MAMBA)


def test_encoders_give_four_levels_at_strides_4_to_32():
    import torch

    want = {ENC.SWIN: (3, 0, 128, 256, 512, 1024), ENC.MAMBA: (3, 0, 80, 160, 320, 640)}
    for arch in ARCHES:
        unet = ENC.build_unet(arch, pretrained=False).eval()
        assert tuple(unet.encoder.out_channels) == want[arch], (arch, unet.encoder.out_channels)
        for h, w in SIZES:
            with torch.no_grad():
                feats = unet.encoder(torch.randn(1, 3, h, w))
            for i, s in enumerate((2, 4, 8, 16, 32), start=1):
                assert feats[i].shape[-2:] == (h // s, w // s), (arch, i, feats[i].shape)
                assert feats[i].shape[1] == want[arch][i]
            with torch.no_grad():
                assert unet(torch.randn(1, 3, h, w)).shape == (1, 1, h, w)


def test_plain_unet_and_maskgeo_train_end_to_end():
    """Both networks on both encoders: output shapes, the project's loss, and gradients reaching every encoder stage."""
    import torch

    torch.manual_seed(0)
    h, w = SIZES[0]
    x = torch.randn(2, 3, h, w)
    mask = torch.zeros(2, h, w, dtype=torch.long)
    mask[1, 40:70, 30:60] = 3
    y = torch.tensor([0, 3])
    for arch in ARCHES:
        for net in (f"m0:{arch}", f"slg:{arch}:A3"):
            spec = N.parse_net(net)
            model = N.build_net(spec, pretrained=False).train()
            out = model(x)
            assert out["cls"].shape == (2, 6) and out["seg"].shape[-2:] == (h, w), (net, {k: v.shape for k, v in out.items()})
            loss_fn = N.make_loss(spec) if spec.kind == "m0" else make_slg_loss("A3")
            total, parts = loss_fn(out, mask, y)
            assert torch.isfinite(total) and parts["ce"] > 0
            total.backward()
            enc = model.body.encoder if spec.kind == "m0" else model.unet.encoder
            named = [(k, p) for k, p in enc.named_parameters() if p.requires_grad]
            no_grad = [k for k, p in named if p.grad is None or not torch.isfinite(p.grad).all()]
            # relative-position tables of Swin windows that the small test image never uses may get no gradient
            no_grad = [k for k in no_grad if "relative_position" not in k]
            assert not no_grad, (net, no_grad[:5])


def test_classifier_uses_the_pretrained_final_norm_of_each_encoder():
    import torch.nn as nn

    for arch in ARCHES:
        unet = ENC.build_unet(arch, pretrained=False)
        head = ENC.classifier(arch, unet, pretrained=False, drop_rate=0.2)
        assert isinstance(head[-1], nn.Linear) and head[-1].in_features == unet.encoder.out_channels[-1]
        if arch == ENC.SWIN:
            assert isinstance(head[1], nn.LayerNorm)
        else:
            bn = head[0][0]
            assert isinstance(bn, nn.BatchNorm2d)
            for k, v in unet.encoder.final_norm_state.items():
                assert (bn.state_dict()[k] == v).all()


def test_trunk_options_of_the_convnext_trunk_are_refused():
    for v in ("A3D", "A3F"):
        try:
            build_slg(ENC.SWIN, v, pretrained=False, scales=(32,))
        except ValueError:
            continue
        raise AssertionError(f"{v} should be refused on Swin-Base")


def test_launcher_entries():
    import json

    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    base = runs["A3_lossmc"]["args"]
    for name, net in (("A3_swinb", f"slg:{ENC.SWIN}:A3"), ("A3_mambavision", f"slg:{ENC.MAMBA}:A3"),
                      ("S10_swinb", f"m0:{ENC.SWIN}"), ("S10_mambavision", f"m0:{ENC.MAMBA}")):
        a = runs[name]["args"]
        assert a[a.index("--net") + 1] == net and "--lossmc" not in a
        for flag in ("--size", "--epochs", "--batch", "--folds", "--gpus", "--seed"):
            assert a[a.index(flag) + 1] == base[base.index(flag) + 1], (name, flag)
        if "mambavision" in name:
            assert runs[name]["pip_nodeps"] == ["mambavision==1.2.0"] and "einops" in runs[name]["pip"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
