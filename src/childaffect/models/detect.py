"""Shared face detection + on-disk cache.

Detection is deterministic per (image, detector) and model-agnostic, so it runs ONCE
per image and is cached as JSON. Every model reads the cache instead of re-detecting.

This module holds the RetinaFace backend (optional dependency, loaded lazily) and its
cache. The four shared-crop models of the paper (EmoNet, EmotiEffLib, DDAMFN++,
OpenFace 3.0) all use FAN-68 landmarks instead (``detector = "fan"``), computed and cached
in ``childaffect.eval.runner``; LibreFace detects its own face.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..paths import dataset_cache_dir
from .base import Detection


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via temp + rename so concurrent users never see a half-written cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)  # atomic on same filesystem


class FaceDetector:
    """Base detector. Subclasses implement `_detect_impl`."""
    name = "base"

    def detect(self, img) -> Detection | None:
        """PIL.Image → Detection (highest-scoring face) or None if no face."""
        return self._detect_impl(img)

    def _detect_impl(self, img) -> Detection | None:
        raise NotImplementedError


class RetinaFaceDetector(FaceDetector):
    name = "retinaface"

    def __init__(self):
        self._model = None  # lazy

    def _ensure(self):
        if self._model is None:
            try:
                from retinaface import RetinaFace  # `retina-face` pip pkg
            except ImportError as e:
                raise ImportError(
                    "RetinaFace not installed. `pip install retina-face` "
                    "(or swap in another detector backend)."
                ) from e
            self._model = RetinaFace

    def _detect_impl(self, img) -> Detection | None:
        self._ensure()
        arr = np.asarray(img)[:, :, ::-1]  # RGB→BGR
        faces = self._model.detect_faces(arr)
        if not isinstance(faces, dict) or not faces:
            return None
        best = max(faces.values(), key=lambda f: f["score"])
        lm = best["landmarks"]
        l5 = np.array([lm["right_eye"], lm["left_eye"], lm["nose"],
                       lm["mouth_right"], lm["mouth_left"]], dtype=np.float32)
        return Detection(np.array(best["facial_area"], np.float32), l5, float(best["score"]))


_DETECTORS = {"retinaface": RetinaFaceDetector}
_instances: dict[str, FaceDetector] = {}


def get_detector(name: str = "retinaface") -> FaceDetector:
    if name not in _DETECTORS:
        raise KeyError(f"unknown detector {name!r}; have: {sorted(_DETECTORS)} "
                       "(FAN landmarks are handled by childaffect.eval.runner.get_fan)")
    if name not in _instances:
        _instances[name] = _DETECTORS[name]()
    return _instances[name]


# ── cache (SHARED, on the dataset mount — all users reuse) ────────────────────
def _cache_path(dataset: str, image_id: str, detector: str) -> Path:
    # dataset = dataset key (e.g. "rafd"); sanitize id so subpaths become flat filenames
    safe = image_id.replace("/", "__").replace(os.sep, "__")
    return dataset_cache_dir(dataset, "detections_v2") / detector / f"{safe}.json"


def detect_cached(img, image_id: str, dataset: str, detector: str = "retinaface") -> Detection | None:
    """Detect with SHARED on-mount caching keyed by (detector, dataset, image_id).

    Cache lives beside the data (`<mount>/<DatasetDir>/.childaffect/detections/...`) so
    every user shares one copy. `img` may be a PIL.Image or a path; a cache hit avoids
    loading the detector at all. Writes are atomic (safe under concurrent users).
    """
    cp = _cache_path(dataset, image_id, detector)
    if cp.exists():
        d = json.loads(cp.read_text())
        if d is None:
            return None
        return Detection(np.array(d["bbox"], np.float32),
                         np.array(d["landmarks5"], np.float32), d["score"])

    if not hasattr(img, "size"):  # a path
        from PIL import Image
        img = Image.open(img).convert("RGB")
    det = get_detector(detector).detect(img)

    _atomic_write_text(cp, json.dumps(None if det is None else {
        "bbox": det.bbox.tolist(), "landmarks5": det.landmarks5.tolist(), "score": det.score,
    }))
    return det
