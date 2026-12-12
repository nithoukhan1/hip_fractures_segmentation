"""New encoders for the U-Net trunk (Step 69, Analysis/41): a larger transformer (Swin-Base) and a Mamba model
(MambaVision-Tiny). The ConvNeXt path of nets.py and slg.py does not come here and is unchanged.

* ``swin_base_patch4_window12_384.ms_in22k_ft_in1k`` (timm; Liu et al., ICCV 2021): hierarchical shifted-window
  transformer, ImageNet-22k pre-trained, 88M parameters (ConvNeXt-Tiny: 28M). Built through smp's timm universal encoder
  with ``strict_img_size=False``, so it takes any input size (padding to whole windows, attention masks computed for the
  actual size). Its own head pools tokens in NHWC order, so the classifier here pools the NCHW feature map instead, then
  applies Swin's pre-trained final LayerNorm.
* ``mambavision_t`` (NVIDIA ``mambavision`` package 1.2.0; Hatamizadeh and Kautz, CVPR 2025): hybrid Mamba-transformer,
  ImageNet-1k pre-trained, 32M parameters, stages of 80, 160, 320 and 640 channels at strides 4 to 32. The first two
  stages are convolutional; in stages 3 and 4 the first half of the blocks use the Mamba selective-scan mixer and the
  second half self-attention, both inside windows (14 x 14 and 7 x 7 tokens). The selective scan is computed by
  ``selective_scan_ref`` below, the plain PyTorch reference of the Mamba paper's recurrence (Gu and Dao 2023), so the
  run needs no compiled CUDA extension and runs on any GPU. The pre-trained weights are downloaded from NVIDIA's
  Hugging Face page and must match the network exactly (checked). The classifier uses MambaVision's own pre-trained
  final BatchNorm, then average pooling, as in MambaVision's classifier.

Licences: Swin weights MIT (timm); MambaVision code NVIDIA Source Code License-NC and weights CC-BY-NC-SA-4.0, which
allow non-commercial research use: the package is installed at run time and not copied into this repository.
"""
from __future__ import annotations

import os
import sys
import types

SWIN = "swin_base_patch4_window12_384.ms_in22k_ft_in1k"
MAMBA = "mambavision_t"
MAMBA_VARIANTS = {"mambavision_t": "mamba_vision_T"}


def is_new(arch: str) -> bool:
    """True for the encoders of this module (the ConvNeXt and SegFormer paths are elsewhere)."""
    return arch in MAMBA_VARIANTS or arch.startswith("swin")


# ------------------------------------------------------------------------------------------------- selective scan


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """The Mamba selective scan in plain PyTorch (the reference of mamba_ssm.ops.selective_scan_interface).

    u, delta: (b, d, l); A: (d, n); B, C: (b, n, l) (input-dependent); D: (d,); z: (b, d, l) or None.
    h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t ;  y_t = C_t . h_t + D u_t ;  y *= silu(z) if z is given.
    Computed in float32 (also under mixed precision: autocast is switched off here, as the CUDA kernel also scans in
    float32) and returned in u's dtype."""
    import torch

    with torch.autocast(device_type=u.device.type, enabled=False):
        return _scan_fp32(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


def _scan_fp32(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state):
    import torch
    import torch.nn.functional as F

    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    A, B, C = A.float(), B.float(), C.float()
    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    x = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    ys = []
    # unbind splits each tensor once (its backward stacks the step gradients once); indexing [:, :, i] inside the loop
    # would allocate a full-size gradient per step in the backward pass (quadratic in the sequence length)
    for da, dbu, c in zip(delta_a.unbind(2), delta_b_u.unbind(2), C.unbind(2)):
        x = da * x + dbu
        ys.append(torch.einsum("bdn,bn->bd", x, c))
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * D.float()[None, :, None]
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(dtype_in)
    return (out, x) if return_last_state else out


def _mambavision_module():
    """Import mambavision's model file with the selective scan bound to selective_scan_ref (no CUDA extension)."""
    name = "mamba_ssm.ops.selective_scan_interface"
    if name not in sys.modules:
        try:
            import mamba_ssm.ops.selective_scan_interface  # noqa: F401  (only to satisfy the import line)
        except Exception:  # not installed (the usual case): a stand-in module with the reference scan
            for pkg in ("mamba_ssm", "mamba_ssm.ops"):
                sys.modules.setdefault(pkg, types.ModuleType(pkg))
            stub = types.ModuleType(name)
            stub.selective_scan_fn = selective_scan_ref
            sys.modules[name] = stub
    try:
        from mambavision.models import mamba_vision as mv
    except ImportError as e:
        raise RuntimeError("MambaVision needs the 'mambavision' package (pip install mambavision==1.2.0 --no-deps, "
                           "and einops); kaggle/runs.json installs it") from e
    mv.selective_scan_fn = selective_scan_ref  # always the same scan, whatever is installed
    return mv


def _load_mambavision_weights(model, variant: str) -> dict:
    import torch

    url = model.default_cfg["url"]
    path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(url))
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.hub.download_url_to_file(url, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)  # NVIDIA's release file (holds non-tensor items)
    sd = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"{variant}: {len(res.missing_keys)} weights missing from {url}: {res.missing_keys[:5]}")
    return {"url": url, "tensors": len(sd), "unexpected": list(res.unexpected_keys)}


# ------------------------------------------------------------------------------------------------- MambaVision encoder


def _mambavision_encoder_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MambaVisionEncoder(nn.Module):
        """smp-style encoder: features [input, (empty stride 2), stride 4, 8, 16, 32], like timm ConvNeXt in smp."""

        def __init__(self, arch: str = MAMBA, pretrained: bool = False, depth: int = 5, output_stride: int = 32,
                     drop_path_rate: float = 0.2):
            super().__init__()
            if depth != 5 or output_stride != 32:
                raise ValueError("MambaVision encoder: depth 5 and output stride 32 only")
            mv = _mambavision_module()
            variant = MAMBA_VARIANTS[arch]
            model = getattr(mv, variant)(pretrained=False, drop_path_rate=drop_path_rate)
            self.weights_info = _load_mambavision_weights(model, variant) if pretrained else None
            self.patch_embed, self.levels = model.patch_embed, model.levels
            self._window_partition, self._window_reverse = mv.window_partition, mv.window_reverse
            d = model.patch_embed.conv_down[3].out_channels
            self.out_channels = (3, 0, d, 2 * d, 4 * d, 8 * d)
            self.output_stride, self._depth = 32, 5
            # MambaVision's own final norm, kept for the classifier (not used by the encoder itself)
            self.final_norm_state = {k: v.detach().clone() for k, v in model.norm.state_dict().items()}

        def _level(self, level, x):
            """One MambaVision stage without its downsampling (the code of MambaVisionLayer.forward)."""
            _, _, h, w = x.shape
            if level.transformer_block:
                ws = level.window_size
                pad_r, pad_b = (ws - w % ws) % ws, (ws - h % ws) % ws
                if pad_r or pad_b:
                    x = F.pad(x, (0, pad_r, 0, pad_b))
                hp, wp = x.shape[2], x.shape[3]
                x = self._window_partition(x, ws)
            for blk in level.blocks:
                x = blk(x)
            if level.transformer_block:
                x = self._window_reverse(x, ws, hp, wp)
                if pad_r or pad_b:
                    x = x[:, :, :h, :w].contiguous()
            return x

        def forward(self, x):
            b, _, h, w = x.shape
            feats = [x, x.new_zeros(b, 0, h // 2, w // 2)]
            y = self.patch_embed(x)
            for level in self.levels:
                y = self._level(level, y)
                feats.append(y)
                if level.downsample is not None:
                    y = level.downsample(y)
            return feats

        def set_in_channels(self, in_channels: int, pretrained: bool = True):
            if in_channels != 3:
                raise ValueError("MambaVision encoder: 3 input channels only")

        def make_dilated(self, output_stride: int):
            raise ValueError("MambaVision encoder: no dilation")

    return MambaVisionEncoder


def _register_mambavision(arch: str, pretrained: bool) -> None:
    from segmentation_models_pytorch import encoders as E

    E.encoders[arch] = {"encoder": _mambavision_encoder_class(), "pretrained_settings": {},
                        "params": {"arch": arch, "pretrained": pretrained}}


# ------------------------------------------------------------------------------------------------- public builders


def build_unet(arch: str, pretrained: bool, classes: int = 1):
    """smp.Unet (default decoder and mask head) on one of this module's encoders."""
    import segmentation_models_pytorch as smp

    if arch in MAMBA_VARIANTS:
        _register_mambavision(arch, pretrained)
        return smp.Unet(encoder_name=arch, encoder_weights=None, in_channels=3, classes=classes)
    if arch.startswith("swin"):
        return smp.Unet(encoder_name=f"tu-{arch}", encoder_weights="imagenet" if pretrained else None, in_channels=3,
                        classes=classes, strict_img_size=False)
    raise ValueError(f"encoders.build_unet: unknown encoder '{arch}'")


def context_path(arch: str, unet, pretrained: bool):
    """(pool, norm) giving the global context vector from the last (1/32, NCHW) feature map, for MaskGeo-Net and the
    plain classifier: Swin = average pool + Swin's pre-trained final LayerNorm; MambaVision = its pre-trained final
    BatchNorm + average pool (norm = identity)."""
    import timm
    import torch.nn as nn

    c = unet.encoder.out_channels[-1]
    if arch.startswith("swin"):
        ref = timm.create_model(arch, pretrained=pretrained, num_classes=0, strict_img_size=False)
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1)), ref.norm
    if arch in MAMBA_VARIANTS:
        bn = nn.BatchNorm2d(c)
        bn.load_state_dict(unet.encoder.final_norm_state)
        return nn.Sequential(bn, nn.AdaptiveAvgPool2d(1), nn.Flatten(1)), nn.Identity()
    raise ValueError(f"encoders.context_path: unknown encoder '{arch}'")


def classifier(arch: str, unet, pretrained: bool, drop_rate: float, n_classes: int = 6):
    """The plain U-Net's class head on the last feature map: context path, dropout, linear."""
    import torch.nn as nn

    pool, norm = context_path(arch, unet, pretrained)
    return nn.Sequential(pool, norm, nn.Dropout(drop_rate), nn.Linear(unet.encoder.out_channels[-1], n_classes))
