"""Language-guided classification with MedSigLIP (Step 71, Analysis/43): written class definitions as extra
supervision, and a plain MedSigLIP image classifier as its baseline.

MedSigLIP (Google Health AI Developer Foundations, 2025; Hugging Face ``google/medsiglip-448``) is a two-tower
vision-language encoder (400M-parameter vision and 400M-parameter text transformer, SigLIP-400M design, 448 x 448
images, 64 text tokens) trained on medical image-text pairs. Access is gated: the Hugging Face account behind the
token (environment variable HF_TOKEN; kaggle/run.py reads it from the Kaggle secret of that name) must have accepted
the Health AI Developer Foundations terms of use. Nothing of MedSigLIP is copied into this repository.

1. ``TextHead`` (MaskGeo-Net variant A3T, slg.py): MaskGeo-Net's own features [global context, region, geometry] are
   projected to MedSigLIP's text-embedding space and compared by cosine similarity with the embeddings of the six
   written class definitions (CLASS_TEXTS, several phrasings per class, averaged): logit_k = s * cos(W f, t_k) + b_k,
   with a learned scale s (initial 10) and per-class bias b_k (initial 0). The class embeddings are fixed; only W, s
   and b are learned. Classes whose definitions are close in language (for example the two Garden groups) start with
   related prototypes, which is the language prior. Everything else is MaskGeo-Net (A3) unchanged.
2. ``MedSigLIPClassifier`` (``cls:medsiglip_448``): the MedSigLIP vision encoder with its own attention-pooling head
   and a new linear layer (6 classes) - the plain image-only baseline. Because a full fine-tune of a 400M ViT does
   not fit the Kaggle time limit, only the last TRAIN_BLOCKS (2) of its 27 blocks, its final norm, its pooling head
   and the new layer are trained (encoder parts at BACKBONE_LR_SCALE of the learning rate, as the RAD-DINO U-Net); the
   rest is frozen. Input 448 x 448 (its native size), mapped from ImageNet to MedSigLIP's normalisation (mean .5,
   standard deviation .5).

Without pretrained weights (tests, ``--no-pretrained``): the class embeddings are fixed seeded random unit vectors and
the classifier is built from the MedSigLIP configuration (``medsiglip_448``) or a small one (``medsiglip_tiny``)
without any download.
"""
from __future__ import annotations

import hashlib
import json
import os

HF_ID = "google/medsiglip-448"
TEXT_DIM = 1152
TEXT_MAX_TOKENS = 64
TRAIN_BLOCKS = 2
BACKBONE_LR_SCALE = 0.25
INIT_SCALE = 10.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Written class definitions, in the style of radiology reports (Garden; Evans-Jensen; Russell-Taylor region).
# Class order = the dataset's 6 classes.
CLASS_TEXTS: list[list[str]] = [
    ["hip radiograph with no fracture of the proximal femur",
     "intact proximal femur with a continuous cortex of the femoral neck and trochanteric region",
     "normal femoral neck and intertrochanteric region without a fracture line"],
    ["non-displaced femoral neck fracture, Garden type I or II",
     "incomplete or valgus-impacted subcapital fracture of the femoral neck without displacement",
     "complete femoral neck fracture without displacement, trabecular alignment preserved"],
    ["displaced femoral neck fracture, Garden type III or IV",
     "complete subcapital femoral neck fracture with partial or full displacement of the femoral head",
     "femoral neck fracture with loss of trabecular alignment and shortening of the neck"],
    ["stable intertrochanteric femur fracture, Evans type I or II",
     "two-part pertrochanteric fracture of the proximal femur with an intact posteromedial cortex",
     "non-comminuted intertrochanteric fracture, undisplaced or displaced, stable pattern"],
    ["unstable comminuted intertrochanteric femur fracture, Evans type III to V",
     "three- or four-part pertrochanteric fracture with a greater or lesser trochanter fragment",
     "multifragmentary intertrochanteric fracture with loss of the posteromedial buttress"],
    ["subtrochanteric femur fracture below the lesser trochanter",
     "fracture of the proximal femoral shaft within five centimetres below the lesser trochanter",
     "subtrochanteric fracture of the proximal femur"],
]

MEDSIGLIP_VISION = dict(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16,
                        image_size=448, patch_size=14)
TINY_VISION = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                   image_size=448, patch_size=14)


def texts_digest() -> str:
    return hashlib.sha256(json.dumps(CLASS_TEXTS).encode()).hexdigest()[:12]


def _hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def class_text_embeddings(pretrained: bool = True, cache_dir: str | None = None):
    """(6, TEXT_DIM) float32 tensor of unit class embeddings, and a description dict.

    pretrained: MedSigLIP's text tower encodes every definition (padding to 64 tokens, as SigLIP was trained), the
    unit embeddings of one class are averaged and normalised again. Cached in the torch hub folder by the digest of
    CLASS_TEXTS, so the fold workers reuse the pre-flight's result. Not pretrained: seeded random unit vectors."""
    import torch
    import torch.nn.functional as F

    if not pretrained:
        g = torch.Generator().manual_seed(2026)
        return F.normalize(torch.randn(len(CLASS_TEXTS), TEXT_DIM, generator=g), dim=1), {
            "source": "random unit vectors (no pretrained weights)", "digest": texts_digest()}
    cache_dir = cache_dir or os.path.join(torch.hub.get_dir(), "checkpoints")
    path = os.path.join(cache_dir, f"medsiglip_class_text_{texts_digest()}.pt")
    if os.path.isfile(path):
        emb = torch.load(path, map_location="cpu")
    else:
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(HF_ID, token=_hf_token())
        model = AutoModel.from_pretrained(HF_ID, token=_hf_token()).eval()
        rows = []
        with torch.no_grad():
            for texts in CLASS_TEXTS:
                ids = tok(texts, padding="max_length", max_length=TEXT_MAX_TOKENS, truncation=True,
                          return_tensors="pt")
                t = model.get_text_features(**ids)
                t = getattr(t, "pooler_output", t)  # newer transformers return an output object
                rows.append(F.normalize(F.normalize(t.float(), dim=1).mean(0), dim=0))
        emb = torch.stack(rows)
        del model
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        torch.save(emb, tmp)
        os.replace(tmp, path)  # atomic: a parallel worker never reads half a file
    if emb.shape != (len(CLASS_TEXTS), TEXT_DIM):
        raise RuntimeError(f"MedSigLIP class embeddings have shape {tuple(emb.shape)}")
    return emb, {"source": HF_ID, "digest": texts_digest(), "texts": CLASS_TEXTS}


def _text_head_class():
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TextHead(nn.Module):
        """logit_k = exp(log_scale) * cos(W f, t_k) + b_k, with fixed class-definition embeddings t (6, D)."""

        def __init__(self, in_dim: int, text_emb):
            super().__init__()
            self.proj = nn.Linear(in_dim, text_emb.shape[1])
            self.register_buffer("text_emb", F.normalize(text_emb.float(), dim=1))
            self.log_scale = nn.Parameter(torch.tensor(math.log(INIT_SCALE)))
            self.bias = nn.Parameter(torch.zeros(text_emb.shape[0]))

        def forward(self, f):
            z = F.normalize(self.proj(f).float(), dim=1)
            scale = self.log_scale.clamp(max=math.log(100.0)).exp()
            return scale * z @ self.text_emb.t() + self.bias

    return TextHead


def text_head(in_dim: int, pretrained: bool):
    emb, info = class_text_embeddings(pretrained)
    head = _text_head_class()(in_dim, emb)
    head.info = info
    return head


def _classifier_class():
    import torch
    import torch.nn as nn

    class MedSigLIPClassifier(nn.Module):
        def __init__(self, name: str = "medsiglip_448", pretrained: bool = True, drop_rate: float = 0.2):
            super().__init__()
            from transformers import SiglipVisionConfig, SiglipVisionModel

            if name == "medsiglip_448" and pretrained:
                self.enc = SiglipVisionModel.from_pretrained(HF_ID, token=_hf_token())
            elif name in ("medsiglip_448", "medsiglip_tiny"):
                cfg = MEDSIGLIP_VISION if name == "medsiglip_448" else TINY_VISION
                self.enc = SiglipVisionModel(SiglipVisionConfig(**cfg))
            else:
                raise ValueError(f"cls:{name}: choose medsiglip_448 (the run) or medsiglip_tiny (tests)")
            vm = getattr(self.enc, "vision_model", self.enc)  # transformers 4.x wraps it; 5.x does not
            for p in self.enc.parameters():
                p.requires_grad = False
            trainable = [*vm.encoder.layers[-TRAIN_BLOCKS:], vm.post_layernorm]
            if getattr(vm, "head", None) is not None:
                trainable.append(vm.head)
            for m in trainable:
                for p in m.parameters():
                    p.requires_grad = True
            self._trainable = trainable
            c = self.enc.config.hidden_size
            self.drop = nn.Dropout(drop_rate)
            self.fc = nn.Linear(c, 6)
            self.backbone_lr_scale = BACKBONE_LR_SCALE
            self.image_size = self.enc.config.image_size
            self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        def backbone_parameters(self):
            return [p for m in self._trainable for p in m.parameters()]

        def forward(self, x):
            import torch.nn.functional as F

            raw = x * self.im_std.to(x.dtype) + self.im_mean.to(x.dtype)    # back to [0, 1]
            v = (raw - 0.5) / 0.5                                            # MedSigLIP's normalisation
            s = self.image_size
            if tuple(v.shape[-2:]) != (s, s):
                v = F.interpolate(v, size=(s, s), mode="bilinear", align_corners=False)
            out = self.enc(pixel_values=v)
            pooled = out.pooler_output                                       # attention-pooling head output
            return {"cls": self.fc(self.drop(pooled.to(self.fc.weight.dtype)))}

    return MedSigLIPClassifier


def build_classifier(name: str, pretrained: bool = True, drop_rate: float = 0.2):
    return _classifier_class()(name, pretrained=pretrained, drop_rate=drop_rate)


def is_medsiglip(arch: str) -> bool:
    return arch.startswith("medsiglip")
