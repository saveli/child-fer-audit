"""DDAMFN++ (Zhang et al. 2023) wrapper — AffectNet-8 discrete (best lightweight acc).

Arch + weights from the upstream submodule `external/ddamfn` (no pip; license
unstated → research-eval only). Uses the published `affecnet8_epoch25_acc0.6469.pth`.

Native output order == AffectNet-8 (verified in `DDAMFN++/affectnet8_test.py`:
class8_names = [Neutral,Happy,Sad,Surprise,Fear,Disgust,Angry,Contempt], where the
ImageFolder dirs are 0..7 so model index i == AffectNet class i). `label_order` is set
explicitly (identity remap, "angry"→anger) and asserted-by-construction via the high
posed-face accuracy in the smoke test.

Forward returns a 3-tuple (out, feat, heads); we use `out`. Preprocessing per the
test script: 112×112 resize + ImageNet norm on a tight face crop (we use the cached
FAN-landmark bbox, +margin). Discrete only — no valence/arousal.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import AffectModel, Detection, register
from ..paths import setting

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DDAMFN_DIR = _REPO_ROOT / "external" / "ddamfn" / "DDAMFN++"

# Native 8-class order (class8_names in affectnet8_test.py) == AffectNet-8.
_NATIVE_8 = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]


def _weights() -> Path:
    env = setting("ddamfn_weights")
    if env:
        return env
    return _DDAMFN_DIR / "checkpoints_ver2.0" / "affecnet8_epoch25_acc0.6469.pth"


@register("ddamfn")
class DDAMFN8(AffectModel):
    detector = "fan"          # reuse cached FAN landmarks for the bbox crop
    self_detect = False
    input_size = 112
    label_order = _NATIVE_8
    extra_keys = ()

    def __init__(self, device: str | None = None, num_head: int = 2, margin: float = 0.1):
        import torch
        from torchvision import transforms
        self.torch = torch
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.margin = margin

        if not _DDAMFN_DIR.exists():
            raise FileNotFoundError(
                f"DDAMFN submodule not found at {_DDAMFN_DIR}. Run:\n"
                f"  git submodule add https://github.com/SainingZhang/DDAMFN external/ddamfn"
            )
        sys.path.insert(0, str(_DDAMFN_DIR))
        from networks.DDAM import DDAMNet  # needs DDAMFN++ on sys.path for `networks`

        net = DDAMNet(num_class=8, num_head=num_head, pretrained=False)
        w = _weights()
        if not w.exists():
            raise FileNotFoundError(f"DDAMFN weights not found at {w}")
        ckpt = torch.load(str(w), map_location="cpu")
        net.load_state_dict(ckpt["model_state_dict"])
        net.to(self.device)
        net.eval()
        self.net = net
        self._tf = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, img, det: Detection):
        """FAN-bbox crop (+margin) → 112 + ImageNet norm (matches affectnet8_test.py)."""
        x1, y1, x2, y2 = [float(v) for v in det.bbox]
        w, h = x2 - x1, y2 - y1
        mx, my = self.margin * w, self.margin * h
        W, H = img.size
        box = (max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))
        return self._tf(img.crop(box).convert("RGB"))

    def features(self, batch):
        """batch = list of CHW tensors → backbone feature map, global-avg-pooled [N, 512]."""
        torch = self.torch
        x = torch.stack(batch).to(self.device)
        with torch.no_grad():
            f = self.net.features(x)        # (N, 512, 7, 7)
            f = f.mean(dim=(2, 3))          # GAP → (N, 512)
        return f.cpu().numpy()

    def predict(self, batch) -> dict:
        torch = self.torch
        x = torch.stack(batch).to(self.device)
        with torch.no_grad():
            out, _feat, _heads = self.net(x)
        logits8 = self.remap_to_affectnet8(out.cpu().numpy())
        return {"logits8": logits8, "extras": [{}] * len(batch)}
