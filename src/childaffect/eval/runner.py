"""Model-agnostic inference loop (factored out of the old eval_emonet.py).

Drives any AffectModel over a list of dataset samples and returns per-sample
predictions. Two paths, chosen per model:

  A. self_detect models (OpenFace3, LibreFace): the model owns detection+crop+
     forward — we hand it image PATHS via `infer_paths`.
  B. shared-detector models (EmoNet=fan, EmotiEffLib/DDAMFN=retinaface): we resolve
     a Detection (cached on the mount, shared across users/models), then
     model.preprocess(img, det) → batched model.predict.

The FAN downscale-for-OOM trick is kept identical to the old eval_emonet. The landmark
cache is keyed by `sample_cache_key` (path relative to the dataset/cache root) in
`landmarks_fan_v2`: the old `landmarks_fan` cache keyed by basename only, so video frames
(`<clip>/f{idx}_{pct}.jpg`) of different clips shared one entry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..paths import dataset_cache_dir, sample_cache_key
from ..models.base import Detection
from ..models.detect import detect_cached


@dataclass
class Sample:
    """Minimal view the runner needs from a dataset record."""
    path: str
    label: int | None
    raw_label: str
    meta: dict
    valence: float | None = None
    subject: str | None = None


@dataclass
class RunResult:
    records: list[dict] = field(default_factory=list)  # per scored sample
    no_face: int = 0
    skipped: int = 0


# ── FAN landmarks (ported from eval_emonet.landmarks_for) ────────────────────────
LANDMARKS_FAN_SUBDIR = "landmarks_fan_v2"   # v1 (`landmarks_fan`) = basename-keyed, collides

_FAN = {}


def get_fan(device: str | None = None):
    """The face-alignment FAN-68 detector used for every shared crop (one per device).

    Callers that pass ``fan=None`` (feature extraction, probes, fine-tuning) get this lazily
    on a cache miss, so a fresh install with an empty landmark cache computes the landmarks
    instead of failing."""
    import torch
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device not in _FAN:
        import face_alignment
        _FAN[device] = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                                    device=device, flip_input=False)
    return _FAN[device]


def _fan_landmarks(path: str, fan, dataset_key: str, image_np, det_max_side=1000):
    """Cached FAN-68 landmarks (orig-image coords) or None. ``fan=None`` -> get_fan()."""
    sid = sample_cache_key(path, dataset_key)
    cp = dataset_cache_dir(dataset_key, LANDMARKS_FAN_SUBDIR) / f"{sid}.json"
    if cp.exists():
        d = json.loads(cp.read_text())
        return None if d is None else np.array(d, np.float32)
    import cv2
    h, w = image_np.shape[:2]
    scale = det_max_side / max(h, w) if max(h, w) > det_max_side else 1.0
    small = cv2.resize(image_np, (int(w * scale), int(h * scale))) if scale != 1.0 else image_np
    if fan is None:
        fan = get_fan()
    preds = fan.get_landmarks(small)
    lm = None if not preds else (np.array(preds[0], np.float32) / scale)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    tmp.write_text(json.dumps(None if lm is None else lm.tolist()))
    tmp.replace(cp)
    return lm


def _load_rgb(path: str) -> np.ndarray:
    """HWC uint8 RGB, grayscale/alpha normalized (matches eval_emonet's skimage path)."""
    from skimage import io
    img = io.imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    return img[..., :3]


def _detection_for(model, path, dataset_key, image_np, fan, meta=None):
    """Resolve a Detection for a shared-detector model (fan or retinaface)."""
    if meta and meta.get("precropped"):
        # image IS the aligned face crop (e.g. ABAW) → full-image bbox, no detection
        h, w = image_np.shape[:2]
        return Detection(bbox=np.array([0, 0, w, h], np.float32),
                         landmarks5=np.zeros((5, 2), np.float32), score=1.0)
    if model.detector == "fan":
        # AffectNet ships precomputed FAN boxes in the pkl → reuse, skip FAN on 4000 imgs.
        if meta and meta.get("bbox_fan") is not None:
            bb = np.asarray(meta["bbox_fan"], np.float32)[:4]  # pkl box is [x1,y1,x2,y2,score]
            return Detection(bbox=bb, landmarks5=np.zeros((5, 2), np.float32), score=1.0)
        lm = _fan_landmarks(path, fan, dataset_key, image_np)
        if lm is None:
            return None
        bb = np.array([lm.min(0)[0], lm.min(0)[1], lm.max(0)[0], lm.max(0)[1]], np.float32)
        return Detection(bbox=bb, landmarks5=lm[:5].astype(np.float32), score=1.0)
    # retinaface (shared on-mount cache; pass np BGR-able PIL via path)
    from PIL import Image
    img = Image.fromarray(image_np)
    return detect_cached(img, sample_cache_key(path, dataset_key), dataset_key, model.detector)


def _argmax8(logits8):
    """argmax over 8 AffectNet classes; -inf (un-emittable) columns never win."""
    return int(np.asarray(logits8, np.float32).argmax())


def run_model(model, samples: list[Sample], dataset_key: str, *, mode: str,
              batch_size: int = 32, device: str = "cuda:0", limit: int | None = None,
              progress_every: int = 100) -> RunResult:
    """Run `model` over `samples`. mode: 'classification' | 'valence'."""
    if limit:
        samples = samples[:limit]
    res = RunResult()

    # filter samples that have no usable target for the requested mode
    usable = []
    for s in samples:
        if mode == "classification" and s.label is None:
            res.skipped += 1
            continue
        if mode == "valence" and s.valence is None:
            res.skipped += 1
            continue
        usable.append(s)

    if getattr(model, "self_detect", False) and hasattr(model, "infer_paths"):
        return _run_self_detect(model, usable, batch_size, res)
    return _run_shared(model, usable, dataset_key, device, batch_size, progress_every, res)


def _record(s: Sample, logits8, val_pred, aro_pred, extras) -> dict:
    return {
        "path": s.path,
        "true_label": s.label,
        "true_raw": s.raw_label,
        "pred_label": _argmax8(logits8) if logits8 is not None else None,
        "logits8": [None if not np.isfinite(x) else float(x) for x in logits8]
                   if logits8 is not None else None,
        "valence_pred": None if val_pred is None else float(val_pred),
        "arousal_pred": None if aro_pred is None else float(aro_pred),
        "valence_true": s.valence,
        "meta": s.meta,
        "extras": extras or {},
        "no_face": logits8 is None,
    }


def _run_self_detect(model, samples, batch_size, res: RunResult) -> RunResult:
    paths = [s.path for s in samples]
    out = []
    for i in range(0, len(paths), batch_size):
        out.extend(model.infer_paths(paths[i:i + batch_size]))
        if (i + batch_size) % (batch_size * 10) == 0:
            print(f"  {min(i + batch_size, len(paths))}/{len(paths)}")
    for s, o in zip(samples, out):
        if o is None or o.get("no_face"):
            res.no_face += 1
            res.records.append(_record(s, None, None, None, None))
            continue
        res.records.append(_record(s, o.get("logits8"), o.get("valence"),
                                   o.get("arousal"), o.get("extras")))
    return res


def _run_shared(model, samples, dataset_key, device, batch_size, progress_every,
                res: RunResult) -> RunResult:
    fan = get_fan(device) if model.detector == "fan" else None

    batch, pend = [], []  # preprocessed items (model-defined), samples awaiting flush

    def flush():
        if not batch:
            return
        # model.predict receives the LIST of preprocessed items and batches its own way
        # (tensor-stack for EmoNet/DDAMFN, np-list for EmotiEffLib's API).
        out = model.predict(batch)
        logits = out["logits8"]
        logits = logits.cpu().numpy() if hasattr(logits, "cpu") else np.asarray(logits)
        val = out.get("valence")
        aro = out.get("arousal")
        val = (val.cpu().numpy() if hasattr(val, "cpu") else val) if val is not None else None
        aro = (aro.cpu().numpy() if hasattr(aro, "cpu") else aro) if aro is not None else None
        extras = out.get("extras") or [None] * len(pend)
        for j, s in enumerate(pend):
            res.records.append(_record(
                s, logits[j],
                None if val is None else val[j],
                None if aro is None else aro[j],
                extras[j]))
        batch.clear(); pend.clear()

    from PIL import Image
    for i, s in enumerate(samples):
        image_np = _load_rgb(s.path)
        det = _detection_for(model, s.path, dataset_key, image_np, fan, s.meta)
        if det is None:
            res.no_face += 1
            res.records.append(_record(s, None, None, None, None))
            continue
        try:
            tensor = model.preprocess(Image.fromarray(image_np), det)
        except Exception:   # degenerate bbox / bad frame → skip, don't kill the run
            res.no_face += 1
            res.records.append(_record(s, None, None, None, None))
            continue
        batch.append(tensor)
        pend.append(s)
        if len(batch) >= batch_size:
            flush()
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  {i + 1}/{len(samples)}")
    flush()
    return res
