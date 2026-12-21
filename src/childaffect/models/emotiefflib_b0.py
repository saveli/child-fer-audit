"""EmotiEffLib (ex-HSEmotion, Savchenko) wrapper — AffectNet-8 + valence/arousal.

pip `emotiefflib` (Apache-2.0). We use the multitask `enet_b0_8_va_mtl` model: it
emits 8 emotion logits AND continuous valence/arousal, so it's the apples-to-apples
match for EmoNet on BOTH axes.

Native class order is ALPHABETICAL (verified in the installed package
`facial_analysis.py`: 0 Anger,1 Contempt,2 Disgust,3 Fear,4 Happiness,5 Neutral,
6 Sadness,7 Surprise) — declared in `label_order` and asserted at construction so a
silent reordering can't corrupt accuracy.

The recognizer takes a pre-cropped RGB face (np.ndarray) and does its own resize +
ImageNet norm internally; we supply a FAN-landmark bbox crop (with margin). No
external detector dependency — reuses the shared FAN-landmark cache.
"""

from __future__ import annotations

import os

import numpy as np

from .base import AffectModel, Detection, register

# Package native 8-class order (idx_to_emotion_class in facial_analysis.py).
_NATIVE_8 = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral",
             "Sadness", "Surprise"]


def _patch_timm_compat():
    """EmotiEffLib ships a model pickled with old timm; new timm's forward reads
    attributes (conv_s2d/bn_s2d/aa) the unpickled blocks lack. Backfill them as None
    class defaults so we can keep the newer timm that openface/libreface need."""
    import torch.nn as nn
    from timm.models import _efficientnet_blocks as B
    for cls in ("DepthwiseSeparableConv", "InvertedResidual", "EdgeResidual", "ConvBnAct"):
        c = getattr(B, cls, None)
        if c is None:
            continue
        # conv_s2d/bn_s2d are guarded by `is not None` in forward → None is fine.
        for attr in ("conv_s2d", "bn_s2d"):
            if not hasattr(c, attr):
                setattr(c, attr, None)
        # aa (anti-alias) is CALLED unconditionally in forward → must be a no-op module.
        if not hasattr(c, "aa"):
            c.aa = nn.Identity()


@register("emotiefflib")
class EmotiEffLib8(AffectModel):
    detector = "fan"          # reuse cached FAN landmarks for the bbox crop (no TF detector)
    self_detect = False
    input_size = 224
    label_order = [n.lower() for n in _NATIVE_8]   # canon_name maps happiness→happy, sadness→sad
    extra_keys = ()

    def __init__(self, device: str | None = None, model_name: str = "enet_b0_8_va_mtl",
                 margin: float = 0.1):
        import torch
        _patch_timm_compat()
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.margin = margin
        self.model_name = model_name
        self.rec = EmotiEffLibRecognizer(engine="torch", model_name=model_name,
                                         device=self.device)
        # fail loud if the package ever reorders its classes
        native = [self.rec.idx_to_emotion_class[i] for i in range(8)]
        assert native == _NATIVE_8, f"EmotiEffLib class order changed: {native}"
        self.is_mtl = "_va_mtl" in model_name

    def preprocess(self, img, det: Detection):
        """FAN-bbox crop (+margin) → RGB uint8 np array (recognizer resizes internally)."""
        x1, y1, x2, y2 = [float(v) for v in det.bbox]
        w, h = x2 - x1, y2 - y1
        mx, my = self.margin * w, self.margin * h
        W, H = img.size
        box = (max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))
        face = img.crop(box)
        return np.asarray(face.convert("RGB"), dtype=np.uint8)  # HWC RGB

    def features(self, batch):
        """batch = list of RGB face arrays → backbone embeddings [N, D] (for linear probe)."""
        return np.asarray(self.rec.extract_features(batch))

    def predict(self, batch) -> dict:
        """batch = list of RGB face arrays → predict_emotions (batched internally)."""
        _, scores = self.rec.predict_emotions(batch, logits=True)
        scores = np.asarray(scores, np.float32)
        emo = scores[:, :8]                      # native-order emotion logits
        logits8 = self.remap_to_affectnet8(emo)  # → AffectNet-8 column order
        out = {"logits8": logits8, "extras": [{}] * len(batch)}
        if self.is_mtl:
            out["valence"] = scores[:, 8]
            out["arousal"] = scores[:, 9]
        return out
