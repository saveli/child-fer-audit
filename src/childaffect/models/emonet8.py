"""EmoNet (8-class) wrapper over the UPSTREAM repo `face-analysis/emonet`.

We import the upstream arch UNMODIFIED (CC BY-NC-ND: no derivatives) and only wrap it.
Setup (one-time, per README/docs):
    git submodule add https://github.com/face-analysis/emonet external/emonet
    # weights ship in the repo: external/emonet/pretrained/emonet_8.pth
Override locations via env CHILDAFFECT_EMONET_REPO / CHILDAFFECT_EMONET_WEIGHTS.

Upstream output class order is [Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger,
Contempt] == AffectNet-8 order, so no remap (label_order = None).
Upstream also emits continuous valence + arousal.

Detector: upstream uses `face-alignment` (FAN/SFD) for its published crop → detector="fan".
The shared RetinaFace bbox is an acceptable fallback but NOT the published preprocessing;
results with the shared crop can therefore differ from the published numbers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import AffectModel, Detection, register
from ..paths import setting

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _emonet_repo() -> Path:
    return setting("emonet_repo") or _REPO_ROOT / "external" / "emonet"


def _emonet_weights() -> Path:
    env = setting("emonet_weights")
    if env:
        return env
    return _emonet_repo() / "pretrained" / "emonet_8.pth"


@register("emonet8")
class EmoNet8(AffectModel):
    detector = "fan"          # upstream's published crop uses face-alignment
    input_size = 256
    label_order = None        # already AffectNet-8 order

    def __init__(self, device: str | None = None):
        import torch
        from torchvision import transforms
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        repo = _emonet_repo()
        if not repo.exists():
            raise FileNotFoundError(
                f"upstream EmoNet repo not found at {repo}. Run:\n"
                f"  git submodule add https://github.com/face-analysis/emonet external/emonet"
            )
        sys.path.insert(0, str(repo))
        from emonet.models import EmoNet as _EmoNet  # upstream arch, unmodified
        from emonet.data_augmentation import DataAugmentor

        self._aug = DataAugmentor(self.input_size, self.input_size)  # FAN-bbox 256 crop
        self._to_tensor = transforms.ToTensor()

        net = _EmoNet(n_expression=8)
        w = _emonet_weights()
        if not w.exists():
            raise FileNotFoundError(f"EmoNet weights not found at {w}")
        state = torch.load(str(w), map_location="cpu")
        state = {k.replace("module.", ""): v for k, v in state.items()}
        net.load_state_dict(state, strict=False)
        net.to(self.device)
        net.eval()  # upstream EmoNet.eval() returns None — don't chain
        self.net = net

    def preprocess(self, img, det: Detection):
        """Faithful upstream crop: FAN-landmark bbox → DataAugmentor(256) → ToTensor.

        Matches scripts/eval_emonet.py exactly (det.bbox = FAN-68 landmarks min/max).
        """
        arr = np.asarray(img)[..., :3]
        crop, _ = self._aug(arr, bb=list(det.bbox))
        return self._to_tensor(np.ascontiguousarray(crop))

    def features(self, batch):
        """batch = list of CHW tensors → 256-d embedding fed to the expr+V/A head [N,256]."""
        torch = self.torch
        x = torch.stack(batch).to(self.device)
        captured = {}
        h = self.net.emo_fc_2.register_forward_pre_hook(
            lambda m, inp: captured.setdefault("z", inp[0].detach()))
        try:
            with torch.no_grad():
                self.net(x)
        finally:
            h.remove()
        return captured["z"].cpu().numpy()

    def predict(self, batch) -> dict:
        """batch = list of CHW tensors from preprocess → stack → EmoNet forward."""
        torch = self.torch
        x = torch.stack(batch).to(self.device)
        with torch.no_grad():
            out = self.net(x)
        return {
            "logits8": out["expression"].cpu(),
            "valence": out["valence"].squeeze(-1).cpu(),
            "arousal": out["arousal"].squeeze(-1).cpu(),
            "extras": [{}] * len(batch),
        }
