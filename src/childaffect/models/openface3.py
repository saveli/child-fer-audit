"""OpenFace 3.0 (CMU) wrapper — multitask: AffectNet-8 emotion + gaze + 8 AUs.

pip `openface-test`. The multitask EfficientNet-B0 head emits emotion(8) + gaze(2) +
AU(8). Emotion is 8-class AffectNet, assumed native AffectNet-8 order (label_order=None),
verified by per-class recall on posed RaFD.

Crop: we DO NOT use OpenFace's bundled RetinaFace for the emotion crop. Its detector is
unreliable across resolutions — on high-res multi-face images (nimh_chefs 3008x1960 → ~49
detections) it returns a tight partial box that collapses accuracy (happy recall 0.17),
while a fixed margin that fixes that over-crops the well-framed sets (RaFD 0.95→0.52).
Instead we feed the SAME shared FAN-landmark crop the other discrete models use
(detector="fan"), so framing is consistent and the comparison is fair. The bundled
detector/landmarker are not loaded.

Gaze (2-vec) + the 8-dim AU output are stored verbatim in `extras`. AU index→AU-number order
(from upstream demo2.py): [AU1, AU2, AU4, AU6, AU9, AU12, AU25, AU26]; index 7 = AU26 jaw drop.
Weights via huggingface_hub
(nutPace/openface_weights) → external/openface3/weights (env CHILDAFFECT_OPENFACE3_WEIGHTS).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .base import AffectModel, Detection, register
from ..paths import setting

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _weights_dir() -> Path:
    return setting("openface3_weights") or _REPO_ROOT / "external" / "openface3" / "weights"


@register("openface3")
class OpenFace3(AffectModel):
    self_detect = False
    detector = "fan"          # shared FAN crop (consistent framing across datasets)
    input_size = 224
    label_order = None        # 8-class, AffectNet-8 order (verified by RaFD per-class recall)
    extra_keys = ("gaze", "au")

    def __init__(self, device: str | None = None, margin: float = 0.2):
        import torch
        from openface.multitask_model import MultitaskPredictor
        self.torch = torch
        self.margin = margin
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        wd = _weights_dir()
        if not (wd / "MTL_backbone.pth").exists():
            raise FileNotFoundError(
                f"OpenFace3 weights not in {wd}. Download with:\n"
                f"  python -c \"from huggingface_hub import snapshot_download as s; "
                f"s(repo_id='nutPace/openface_weights', local_dir='{wd}', repo_type='model')\"")
        self.mt = MultitaskPredictor(str(wd / "MTL_backbone.pth"), device=self.device)

    def preprocess(self, img, det: Detection):
        """FAN-bbox crop (+margin) → BGR uint8 (mt.predict does BGR→RGB + resize224+norm)."""
        x1, y1, x2, y2 = [float(v) for v in det.bbox]
        w, h = x2 - x1, y2 - y1
        mx, my = self.margin * w, self.margin * h
        W, H = img.size
        box = (max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my))
        rgb = np.asarray(img.crop(box).convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1].copy()   # → BGR (mt.predict converts back to RGB)

    def features(self, batch):
        """batch = list of BGR face crops → MTL backbone embeddings [N, D] (pre-head)."""
        import numpy as np
        embs = []
        for face in batch:
            t = self.mt.preprocess(face)            # (1,C,224,224) on device
            with self.torch.no_grad():
                f = self.mt.model.base_model(t)
            embs.append(f.squeeze(0).cpu().numpy())
        return np.stack(embs)

    def predict(self, batch) -> dict:
        logits, extras = [], []
        for face in batch:
            emo, gaze, au = self.mt.predict(face)
            logits.append(emo.squeeze(0).cpu().numpy().astype(np.float32))
            extras.append({"gaze": gaze.squeeze(0).cpu().tolist(),
                           "au": au.squeeze(0).cpu().tolist()})
        return {"logits8": np.stack(logits), "extras": extras}


@register("openface3_selfdet")
class OpenFace3SelfDetect(OpenFace3):
    """OpenFace 3.0 run END-TO-END AS SHIPPED: its own bundled RetinaFace, not the shared crop.

    The main wrapper substitutes the shared FAN crop because the bundled detector is
    unreliable on high-resolution child images. That leaves the setup neither fully
    end-to-end nor fully controlled, so both variants are reported. This class is the end-to-end arm.

    Faithfulness: `FaceDetector.get_face` takes the top-scoring detection and crops it tight,
    with no margin, exactly as upstream does. We do not add a margin, because the margin is
    precisely the free parameter that decides the outcome (a margin that repairs the
    high-resolution sets over-crops the well-framed ones), so choosing one would be us
    tuning the baseline rather than reporting the shipped system.

    Images where the bundled detector finds nothing are reported as no_face, NOT silently
    dropped: detection failure is a deployment property of the shipped system and is the
    finding here.
    """

    self_detect = True

    def __init__(self, device: str | None = None, margin: float = 0.0):
        super().__init__(device=device, margin=margin)
        import contextlib
        import os
        from openface.face_detection import FaceDetector
        wd = _weights_dir()

        @contextlib.contextmanager
        def _cwd(p):
            old = os.getcwd()
            os.chdir(p)
            try:
                yield
            finally:
                os.chdir(old)

        # Upstream RetinaFace.__init__ ignores the model_path it is handed and torch.loads a
        # hardcoded relative "./weights/mobilenetV1X0.25_pretrain.tar", so it only works when
        # cwd is the weights' parent. Same class of runtime shim as the other wrappers carry
        # (in-process only); no site-packages edits.
        # Alignment_RetinaFace.pth is the detector checkpoint upstream demo.py loads;
        # mobilenetV1X0.25_pretrain.tar is only the backbone the hardcoded path above wants.
        with _cwd(wd.parent):
            self.det = FaceDetector(model_path=str(wd / "Alignment_RetinaFace.pth"),
                                    device=self.device)

    def infer_paths(self, paths: list[str]) -> list[dict]:
        out = []
        for p in paths:
            face = None
            try:
                face, _ = self.det.get_face(str(p))
            except Exception:
                face = None
            if face is None or getattr(face, "size", 0) == 0 or min(face.shape[:2]) < 2:
                out.append({"logits8": None, "extras": {"detector": "bundled_retinaface",
                                                        "detected": False}, "no_face": True})
                continue
            emo, gaze, au = self.mt.predict(np.ascontiguousarray(face))
            out.append({
                "logits8": emo.squeeze(0).cpu().numpy().astype(np.float32).tolist(),
                "extras": {"gaze": gaze.squeeze(0).cpu().tolist(),
                           "au": au.squeeze(0).cpu().tolist(),
                           "detector": "bundled_retinaface", "detected": True},
                "no_face": False,
            })
        return out
