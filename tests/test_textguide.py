"""Checks of the language-guided run (Step 71, Analysis/43): src/femurseg/textguide.py (class-definition text head,
plain MedSigLIP classifier), MaskGeo-Net variant A3T in slg.py, the MedSigLIP branch of nets.build_net, and the Hugging
Face token check of kaggle/run.py. No downloads.

Run with ``python tests/test_textguide.py`` or pytest.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "kaggle"))
from femurseg import nets as N  # noqa: E402
from femurseg import textguide as TG  # noqa: E402

CONVNEXT = "convnext_tiny.fb_in22k_ft_in1k"


def test_class_definitions_and_random_embeddings():
    import torch

    assert len(TG.CLASS_TEXTS) == 6 and all(len(t) >= 3 for t in TG.CLASS_TEXTS)
    assert "Garden" in TG.CLASS_TEXTS[1][0] and "Garden" in TG.CLASS_TEXTS[2][0]
    assert "Evans" in TG.CLASS_TEXTS[3][0] and "Evans" in TG.CLASS_TEXTS[4][0]
    assert "subtrochanteric" in TG.CLASS_TEXTS[5][0] and "no fracture" in TG.CLASS_TEXTS[0][0]
    e1, info = TG.class_text_embeddings(pretrained=False)
    e2, _ = TG.class_text_embeddings(pretrained=False)
    assert e1.shape == (6, TG.TEXT_DIM) and torch.equal(e1, e2)
    assert torch.allclose(e1.norm(dim=1), torch.ones(6), atol=1e-5) and "random" in info["source"]


def test_pretrained_embeddings_are_read_from_the_cache():
    import torch
    import torch.nn.functional as F

    with tempfile.TemporaryDirectory() as d:
        want = F.normalize(torch.randn(6, TG.TEXT_DIM), dim=1)
        torch.save(want, os.path.join(d, f"medsiglip_class_text_{TG.texts_digest()}.pt"))
        got, info = TG.class_text_embeddings(pretrained=True, cache_dir=d)  # no download: the cache is used
        assert torch.equal(got, want) and info["source"] == TG.HF_ID and info["texts"] == TG.CLASS_TEXTS


def test_text_head_formula_and_gradients():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    head = TG.text_head(40, pretrained=False)
    f = torch.randn(5, 40)
    z = F.normalize(head.proj(f), dim=1)
    want = TG.INIT_SCALE * z @ head.text_emb.t()
    assert torch.allclose(head(f), want, atol=1e-5)
    names = {n for n, _ in head.named_parameters()}
    assert names == {"proj.weight", "proj.bias", "log_scale", "bias"}  # the class embeddings stay fixed
    F.cross_entropy(head(f), torch.tensor([0, 1, 2, 3, 5])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_a3t_is_a3_with_only_the_class_layer_changed():
    import torch

    from femurseg.slg import build_slg, make_slg_loss

    torch.manual_seed(1)
    a3 = build_slg(CONVNEXT, "A3", pretrained=False, scales=(32,))
    torch.manual_seed(1)
    a3t = build_slg(CONVNEXT, "A3T", pretrained=False, scales=(32,))
    s3, s3t = a3.state_dict(), a3t.state_dict()
    shared = [k for k in s3 if not k.startswith("fc.")]
    assert all(k in s3t and torch.equal(s3[k], s3t[k]) for k in shared)  # every other weight starts identical
    assert {k for k in s3t if k.startswith("fc.")} == {"fc.proj.weight", "fc.proj.bias", "fc.text_emb", "fc.log_scale",
                                                     "fc.bias"}
    x = torch.randn(2, 3, 128, 96)
    mask = torch.zeros(2, 128, 96, dtype=torch.long)
    mask[1, 40:80, 30:60] = 2
    a3t.train()
    out = a3t(x)
    assert out["cls"].shape == (2, 6) and out["seg"].shape == (2, 1, 128, 96)
    total, parts = make_slg_loss("A3T")(out, mask, torch.tensor([0, 2]))
    total.backward()
    assert torch.isfinite(total) and a3t.fc.proj.weight.grad is not None and a3t.fc.log_scale.grad is not None
    assert N.parse_net(f"slg:{CONVNEXT}:A3T").variant == "A3T"


def test_medsiglip_classifier_trains_only_its_last_blocks():
    import torch

    spec = N.parse_net("cls:medsiglip_tiny")
    m = N.build_net(spec, pretrained=False).train()
    out = m(torch.randn(2, 3, 96, 64))  # any input size: resized to 448 x 448 inside
    assert out["cls"].shape == (2, 6)
    vm = getattr(m.enc, "vision_model", m.enc)
    layers = vm.encoder.layers
    frozen = [p.requires_grad for p in layers[0].parameters()] + [p.requires_grad for p in vm.embeddings.parameters()]
    assert not any(frozen)
    assert all(p.requires_grad for p in layers[-1].parameters()) and all(p.requires_grad for p in m.fc.parameters())
    groups = N.param_groups(m, 0.05, lr=1e-3)
    slow = {id(p) for g in groups if g.get("lr") == 1e-3 * TG.BACKBONE_LR_SCALE for p in g["params"]}
    assert {id(p) for p in layers[-1].parameters()} <= slow and not ({id(p) for p in m.fc.parameters()} & slow)
    out["cls"].sum().backward()
    assert layers[-1].mlp.fc1.weight.grad is not None and layers[0].mlp.fc1.weight.grad is None


def test_medsiglip_normalisation():
    import torch

    m = TG.build_classifier("medsiglip_tiny", pretrained=False).eval()
    seen = {}
    m.enc.register_forward_pre_hook(lambda mod, a, kw: seen.update(v=kw["pixel_values"]), with_kwargs=True)
    mean = torch.tensor(TG.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(TG.IMAGENET_STD).view(1, 3, 1, 1)
    grey = (torch.full((1, 3, 448, 448), 0.5) - mean) / std  # a mid-grey image after ImageNet normalisation
    with torch.no_grad():
        m(grey)
    assert torch.allclose(seen["v"], torch.zeros_like(seen["v"]), atol=1e-5)  # mid-grey = 0 for MedSigLIP


def test_full_medsiglip_configuration_builds_without_download():
    m = TG.build_classifier("medsiglip_448", pretrained=False)
    assert m.enc.config.hidden_size == TG.TEXT_DIM and m.enc.config.image_size == 448
    n = sum(p.numel() for p in m.enc.parameters())
    assert 400e6 < n < 450e6, n  # the 400M-parameter vision encoder
    assert len(getattr(m.enc, "vision_model", m.enc).encoder.layers) == 27


def test_hugging_face_token_check(monkeypatch=None):
    import importlib

    import run as R

    importlib.reload(R)
    assert R.hf_token_problem({}) == ""
    old = os.environ.pop("HF_TOKEN", None)
    try:
        p = R.hf_token_problem({"hf_token": True})
        assert "HF_TOKEN" in p  # outside Kaggle: no secret
        os.environ["HF_TOKEN"] = "hf_dummy"
        import huggingface_hub

        real = huggingface_hub.hf_hub_download

        def refuse(*a, **k):
            raise PermissionError("gated")

        huggingface_hub.hf_hub_download = refuse
        assert "no Hugging Face access" in R.hf_token_problem({"hf_token": True})
        huggingface_hub.hf_hub_download = lambda *a, **k: "config.json"
        assert R.hf_token_problem({"hf_token": True}) == "" and os.environ["HF_TOKEN"] == "hf_dummy"
        huggingface_hub.hf_hub_download = real
    finally:
        os.environ.pop("HF_TOKEN", None)
        if old is not None:
            os.environ["HF_TOKEN"] = old


def test_launcher_entries():
    import json

    runs = json.loads((REPO / "kaggle" / "runs.json").read_text())
    base = runs["A3_lossmc"]["args"]
    a = runs["A3_text"]["args"]
    assert a[a.index("--net") + 1] == f"slg:{CONVNEXT}:A3T" and "--lossmc" not in a
    assert [x for x in a if x != f"slg:{CONVNEXT}:A3T"] == [x for x in base if x not in ("--lossmc",
                                                                                         f"slg:{CONVNEXT}:A3")]
    s = runs["S12_medsiglip"]["args"]
    assert s[s.index("--net") + 1] == "cls:medsiglip_448" and s[s.index("--size") + 1] == "448x448"
    for flag in ("--epochs", "--batch", "--folds", "--gpus", "--seed"):
        assert s[s.index(flag) + 1] == base[base.index(flag) + 1]
    assert runs["A3_text"]["hf_token"] and runs["S12_medsiglip"]["hf_token"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
