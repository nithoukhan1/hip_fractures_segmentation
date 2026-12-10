"""Checks of the last round's two training options (Analysis/30, Step 59): masked-image self-pretraining
(src/femurseg/selfpretrain.py) and early-learning regularisation (src/femurseg/elr.py). Needs torch, timm, smp.

Run with ``python tests/test_last_round.py`` or pytest. No downloads: every network is built without ImageNet weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from femurseg import elr as ELR  # noqa: E402
from femurseg import nets as N  # noqa: E402
from femurseg import selfpretrain as SP  # noqa: E402

CONVNEXT = "convnext_tiny.fb_in22k_ft_in1k"
H, W = 128, 96


def _nets():
    import torch

    torch.manual_seed(0)
    a3 = N.build_net(N.parse_net(f"slg:{CONVNEXT}:A3"), pretrained=False).eval()
    torch.manual_seed(0)
    m0 = N.build_net(N.parse_net(f"m0:{CONVNEXT}"), pretrained=False).eval()
    return {"A3": a3, "m0": m0}


def test_patch_mask_hides_exactly_the_ratio():
    import torch

    g = torch.Generator()
    g.manual_seed(0)
    m = SP.random_patch_mask(4, H, W, 0.6, 32, g, "cpu")
    assert m.shape == (4, 1, H // 32, W // 32)
    n = (H // 32) * (W // 32)
    assert torch.all(m.view(4, -1).sum(1) == round(0.6 * n))


def test_find_unet_and_hidden_content_cannot_leak():
    """The redrawn image must not depend on what is under the hidden patches, for MaskGeo-Net and the backbone."""
    import torch
    import torch.nn.functional as F

    for name, net in _nets().items():
        unet = SP.find_unet(net)
        assert unet is (net.unet if name == "A3" else net.body)
        extra = SP.make_pretrainer(unet)
        g = torch.Generator()
        g.manual_seed(3)
        hidden = SP.random_patch_mask(2, H, W, 0.6, 32, g, "cpu")
        x = torch.randn(2, 3, H, W)
        hid_full = F.interpolate(hidden, size=(H, W), mode="nearest")
        x2 = x + 5.0 * torch.randn_like(x) * hid_full     # change only hidden pixels
        with torch.no_grad():
            a, b = SP.mim_forward(unet, extra, x, hidden), SP.mim_forward(unet, extra, x2, hidden)
        assert a.shape == (2, 1, H, W)
        assert torch.allclose(a, b, atol=1e-5), name


def test_mim_loss_counts_only_hidden_non_padding_patches():
    import torch

    raw = torch.rand(1, 1, 64, 64)
    raw[..., :32, :32] = 0.0                   # patch 0: pure black padding
    hidden = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])  # patches 0 and 1 hidden, 2 and 3 visible
    pred = torch.zeros(1, 1, 64, 64)
    pred[..., 32:, :] = 100.0                  # huge error on the visible patches only
    loss, use = SP.mim_loss(pred, raw, hidden, 32)
    # only patch 1 counts; with pred 0 its loss is the mean of its squared normalised pixels, about 1
    assert 0.9 < float(loss) < 1.01 and abs(use - 0.25) < 1e-6


def test_self_pretrain_changes_only_encoder_and_decoder():
    import torch

    for name, net in _nets().items():
        before = {k: v.clone() for k, v in net.state_dict().items()}
        x = (torch.rand(8, 1, H, W) * 255).to(torch.uint8)
        loader = [(x[:4], None, None), (x[4:], None, None)]
        info = SP.self_pretrain(net, loader, torch.device("cpu"), epochs=2, amp=False, seed=0, log=lambda t: None)
        after = net.state_dict()
        assert set(after) == set(before), name          # no new or lost weights in the network
        assert info["optimizer_steps"] == 4 and len(info["curve"]) == 2
        changed = {k for k in after if not torch.equal(after[k], before[k])}
        enc = [k for k in after if ".encoder." in f".{k}" and after[k].dtype.is_floating_point and after[k].ndim > 1]
        assert any(k in changed for k in enc), name
        for k in changed:
            assert ".encoder." in f".{k}" or ".decoder." in f".{k}", (name, k)


def test_elr_term_matches_the_paper_and_is_off_at_lambda_zero():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    logits = torch.randn(4, 6, requires_grad=True)
    y = torch.tensor([0, 2, 3, 5])

    def base(out, mask, yy):
        ce = F.cross_entropy(out["cls"], yy)
        return ce, {"ce": float(ce.detach())}

    st = ELR.ELRState(10, beta=0.7, lam=3.0)
    idx = torch.tensor([1, 4, 7, 9])
    fn = ELR.wrap_elr_loss(base, st)
    total, parts = fn({"cls": logits}, None, y, idx)
    p = F.softmax(logits.detach(), 1).clamp(1e-4, 1 - 1e-4)
    t = 0.3 * p / p.sum(1, keepdim=True)
    want = F.cross_entropy(logits.detach(), y) + 3.0 * torch.log(1 - (t * p).sum(1)).mean()
    assert torch.allclose(total.detach(), want, atol=1e-5) and "elr" in parts
    assert torch.allclose(st.t[idx], t, atol=1e-6) and float(st.t[0].abs().sum()) == 0.0
    total.backward()
    assert torch.isfinite(logits.grad).all()
    st0 = ELR.ELRState(10, lam=0.0)
    t0, _ = ELR.wrap_elr_loss(base, st0)({"cls": logits.detach()}, None, y, idx)
    assert torch.allclose(t0, F.cross_entropy(logits.detach(), y))


def test_options_are_off_by_default():
    import train_net as T

    a = T.parse_args(["--net", f"m0:{CONVNEXT}", "--out", "/tmp/x"])
    assert a.selfpretrain_epochs == 0 and a.elr is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
