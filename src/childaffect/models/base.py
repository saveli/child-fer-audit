"""Model abstraction + registry.

Every affect model (EmoNet now; HSEmotion/POSTER++/DDAMFN later) is wrapped so the
eval/finetune code is model-agnostic:

    detect (shared, cached) → model.preprocess(img, det) → model.predict(batch)
    → remap native classes to AffectNet-8 → metrics

Each model OWNS its preprocessing (crop/align/size/norm) because the SOTA models
disagree (EmoNet 256 FAN-affine, HSEmotion 224 bbox, POSTER++ 224 5-pt, DDAMFN 112
ArcFace). The harness only provides a shared `Detection` (bbox + 5 landmarks).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..labels import AFFECTNET8, canon_name


@dataclass
class Detection:
    """Output of the shared face detector for one image."""
    bbox: np.ndarray         # [x1, y1, x2, y2] in pixels
    landmarks5: np.ndarray   # [5, 2] (eye_l, eye_r, nose, mouth_l, mouth_r), pixels
    score: float


class AffectModel(ABC):
    """Common interface for every affect model.

    Subclass attributes:
      name          registry key
      detector      which detector this model needs ("retinaface" default, "fan" for EmoNet).
                    Only consulted when self_detect is False.
      self_detect   True if the model runs its OWN face detection/alignment from the raw
                    image (OpenFace3, LibreFace). Such models implement `infer_paths`
                    instead of preprocess/predict and ignore the shared Detection.
      input_size    square input edge
      label_order   native class names in the model's output order; used to remap → AffectNet-8.
                    None means the model already emits AffectNet-8 order.
      extra_keys    names of per-sample auxiliary outputs the model emits (aus/gaze/...),
                    stored verbatim in the prediction `extras` and persisted downstream.

    Two execution paths (the runner picks based on `self_detect`/`infer_paths`):
      A. shared-detector models: preprocess(img, det) → predict(batch)
      B. self-detecting models : infer_paths(paths) -> list[dict] (one per image)
    Both yield the same per-sample schema: logits8 (AffectNet-8 order), optional
    valence/arousal, and an `extras` dict.
    """

    name: str = "base"
    detector: str = "retinaface"
    self_detect: bool = False
    input_size: int = 224
    label_order: list[str] | None = None
    extra_keys: tuple[str, ...] = ()

    @property
    def scored_classes(self) -> list[int]:
        """AffectNet-8 indices this model can actually emit (8-class → 0..7).

        A model whose `label_order` lacks a class can never predict it; this records
        that for the summary JSON so a reader knows e.g. contempt was un-emittable.
        """
        if self.label_order is None:
            return list(range(8))
        idxs = {AFFECTNET8[canon_name(n)] for n in self.label_order
                if canon_name(n) in AFFECTNET8}
        return sorted(idxs)

    def preprocess(self, img: "PIL.Image.Image", det: Detection | None):  # noqa: F821
        """One image + its detection → a CHW float tensor in this model's convention.

        Not used by self_detect models (they implement `infer_paths`)."""
        raise NotImplementedError

    def predict(self, batch) -> dict:
        """Batched tensor → dict: logits8 [N,8] (AffectNet-8 order, post-remap);
        optional valence/arousal [N]; extras: list[dict] length N.

        Not used by self_detect models (they implement `infer_paths`)."""
        raise NotImplementedError

    # self_detect models override this; the runner prefers it when present.
    # def infer_paths(self, paths: list[str]) -> list[dict]:
    #     """list of image paths → list of per-sample dicts with keys:
    #     logits8 (list[8] or None per class), valence?, arousal?, extras (dict),
    #     no_face (bool)."""

    # ── shared helper: native class order → AffectNet-8 column order ──────────
    def remap_to_affectnet8(self, logits: np.ndarray) -> np.ndarray:
        """Reorder a model's native-order logits into AffectNet-8 column order.

        Native classes absent from AffectNet-8 are dropped; missing ones get -inf.
        Native names are normalized via labels.canon_name (happiness→happy, angry→anger…).
        """
        if self.label_order is None:
            return logits
        out = np.full((logits.shape[0], 8), -np.inf, dtype=logits.dtype)
        for src_idx, name in enumerate(self.label_order):
            dst = AFFECTNET8.get(canon_name(name))
            if dst is not None:
                out[:, dst] = logits[:, src_idx]
        return out


# ── registry ──────────────────────────────────────────────────────────────────
REGISTRY: dict[str, Callable[..., AffectModel]] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def load_model(name: str, **kwargs) -> AffectModel:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)
