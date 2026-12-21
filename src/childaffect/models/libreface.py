"""LibreFace (USC, WACV 2024) wrapper — AffectNet-8 emotion + AU detection + AU intensity.

pip `libreface` (USC research-only license — flag before non-academic use). Torch
backend, 8-class expression in AffectNet order (upstream libreface/__init__.py:36:
[Neutral,Happiness,Sadness,Surprise,Fear,Disgust,Anger,Contempt]) → label_order=None.

Self-detecting via MediaPipe FaceMesh. BUT py3.13 mediapipe wheels (0.10.3x) ship only
the new `tasks` API — the legacy `solutions.face_mesh` that LibreFace imports is gone,
and the version that has it (0.10.5) has no py3.13 wheel. The two are the SAME 478-pt
FaceMesh TFLite model with identical indices (a repackaging, not a method change), so we
install a runtime `solutions.face_mesh` shim backed by `tasks.vision.FaceLandmarker`.
This keeps LibreFace in the single shared env with faithful alignment — no
site-packages edits, no sidecar env.

LibreFace returns a HARD expression label (no logits), so logits8 is a one-hot over the
predicted AffectNet-8 class. AU detection (binary) + AU intensity (0-5) go to `extras`.
Weights auto-download (gdown). FaceMesh model + libreface weights live under
external/libreface (override with env CHILDAFFECT_LIBREFACE_DIR).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .base import AffectModel, register
from ..labels import AFFECTNET8, canon_name
from ..paths import setting, shared_cache_dir

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FACEMESH_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                 "face_landmarker/float16/1/face_landmarker.task")


def _libreface_dir() -> Path:
    return setting("libreface_dir") or _REPO_ROOT / "external" / "libreface"


def _aligned_cache_dir() -> Path:
    """Shared cache for LibreFace's MediaPipe-aligned crops (reused across runs/models).

    Aligning ~50k images with mediapipe (CPU) is the LibreFace bottleneck; caching the
    aligned crop on the mount means it is paid once, ever. Override root with CHILDAFFECT_CACHE_ROOT.
    """
    return shared_cache_dir() / "libreface_aligned"


def _cache_key(path: str) -> str:
    return hashlib.sha1(os.path.abspath(path).encode()).hexdigest()


# ---- module-level workers for CPU-parallel mediapipe alignment (picklable) ----
_W_TEMP = None


def _align_worker_init(model_path, temp_dir):
    global _W_TEMP
    _W_TEMP = temp_dir
    from PIL import Image                       # Pillow 12 removed ANTIALIAS; libreface uses it
    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.LANCZOS
    _install_facemesh_shim(model_path)         # build the tasks landmarker once per process


def _align_worker(args):
    raw, cache = args
    try:
        import shutil
        from libreface.detect_mediapipe_image import get_aligned_image
        aligned, _, _ = get_aligned_image(raw, temp_dir=_W_TEMP)
        shutil.copyfile(aligned, cache)
        return True
    except Exception:
        return False


def _install_facemesh_shim(model_path: str):
    """Expose a `mediapipe.solutions.face_mesh.FaceMesh` backed by the tasks API.

    LibreFace calls `mp.solutions.face_mesh.FaceMesh(...).process(rgb)` and reads
    `results.multi_face_landmarks[k].landmark[i].x/y/z`. We reproduce that interface
    over `tasks.vision.FaceLandmarker` (same 478-pt model)."""
    import sys
    import types
    import mediapipe as mp
    if getattr(mp, "solutions", None) is not None and hasattr(mp.solutions, "face_mesh"):
        return
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    class _Result:
        def __init__(self, faces):
            # each `faces[k]` is already a list of NormalizedLandmark with .x/.y/.z
            self.multi_face_landmarks = [types.SimpleNamespace(landmark=f) for f in faces] or None

    # libreface constructs FaceMesh(...) PER IMAGE; creating/destroying a FaceLandmarker
    # 4000× leaks memory → OOM. Cache ONE landmarker and reuse it.
    _cache = {}

    def _get_landmarker():
        if "lm" not in _cache:
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                num_faces=2, min_face_detection_confidence=0.5,
                output_face_blendshapes=False, output_facial_transformation_matrixes=False)
            _cache["lm"] = vision.FaceLandmarker.create_from_options(opts)
        return _cache["lm"]

    class FaceMesh:
        def __init__(self, **_):
            self._lm = _get_landmarker()

        def process(self, image_rgb):
            res = self._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=np.ascontiguousarray(image_rgb)))
            return _Result(res.face_landmarks)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass  # keep the cached landmarker alive across images

    face_mesh_mod = types.ModuleType("mediapipe.solutions.face_mesh")
    face_mesh_mod.FaceMesh = FaceMesh
    solutions_mod = types.ModuleType("mediapipe.solutions")
    solutions_mod.face_mesh = face_mesh_mod
    mp.solutions = solutions_mod
    sys.modules["mediapipe.solutions"] = solutions_mod
    sys.modules["mediapipe.solutions.face_mesh"] = face_mesh_mod


@register("libreface")
class LibreFace(AffectModel):
    self_detect = True
    label_order = None        # 8-class, AffectNet order (upstream __init__.py:36)
    extra_keys = ("action_units", "au_intensity", "gaze", "head_pose")

    def __init__(self, device: str | None = None):
        import torch
        from PIL import Image
        if not hasattr(Image, "ANTIALIAS"):  # removed in Pillow 10+; libreface still uses it
            Image.ANTIALIAS = Image.LANCZOS
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        d = _libreface_dir()
        d.mkdir(parents=True, exist_ok=True)
        model_path = d / "face_landmarker.task"
        if not model_path.exists():
            import urllib.request
            urllib.request.urlretrieve(_FACEMESH_URL, model_path)
        _install_facemesh_shim(str(model_path))
        import libreface
        self._lf = libreface
        self._weights_dir = str(d / "weights")
        self._temp_dir = str(d / "tmp")

    def _fer_solver(self):
        """Build (once) LibreFace's FER solver to expose its penultimate features."""
        if getattr(self, "_fer", None) is not None:
            return self._fer
        from libreface.Facial_Expression_Recognition.inference import ConfigObject
        from libreface.Facial_Expression_Recognition.solver_inference_image import \
            solver_inference_image
        wd = self._weights_dir
        opts = ConfigObject({
            "seed": 0, "data_root": "", "data": "AffectNet", "image_size": 224,
            "num_labels": 8, "dropout": 0.1, "hidden_dim": 128, "sigma": 10.0,
            "student_model_name": "repvgg", "fm_distillation": True, "grad": True,
            "ckpt_path": f"{wd}/Facial_Expression_Recognition/weights/repvgg.pt",
            "weights_download_id": "1yPBUjPhkwcIkRLt47-JJRLRD7rCwPIVU", "device": self.device,
        })
        self._fer = solver_inference_image(opts).to(self.device)
        self._fer.student_model.eval()
        return self._fer

    def features_paths(self, paths, workers=None):
        """image paths → penultimate FER features [list of np vecs, None if no face].

        CPU-parallel MediaPipe alignment (cached under the cache root, paid once), then a single
        batched GPU pass through the RepVGG student model capturing its features (2nd output)."""
        import torch
        fer = self._fer_solver()
        cdir = _aligned_cache_dir(); cdir.mkdir(parents=True, exist_ok=True)
        cpaths = [cdir / f"{_cache_key(p)}.png" for p in paths]
        todo = [(p, str(cp)) for p, cp in zip(paths, cpaths) if not cp.exists()]
        if todo:
            import multiprocessing as mp
            n = workers or max(1, (os.cpu_count() or 4) - 2)
            model_path = str(_libreface_dir() / "face_landmarker.task")
            ctx = mp.get_context("spawn")
            with ctx.Pool(n, initializer=_align_worker_init,
                          initargs=(model_path, self._temp_dir)) as pool:
                for _ in pool.imap_unordered(_align_worker, todo, chunksize=8):
                    pass
        # batched GPU forward on the cached aligned crops
        out = [None] * len(paths)
        tens, idx = [], []
        for i, cp in enumerate(cpaths):
            if cp.exists():
                try:
                    tens.append(fer.read_and_transform_image(str(cp))); idx.append(i)
                except Exception:
                    pass
        for j in range(0, len(tens), 256):
            bt = torch.stack(tens[j:j + 256]).to(self.device)
            with torch.no_grad():
                _, feat = fer.student_model(bt)
            for k, ii in enumerate(idx[j:j + 256]):
                out[ii] = feat[k].cpu().numpy()
        return out

    def _one_hot(self, expr: str):
        idx = AFFECTNET8.get(canon_name(expr or ""))
        v = np.full(8, -np.inf, np.float32)
        if idx is not None:
            v[idx] = 1.0
        return v

    def infer_paths(self, paths: list[str]) -> list[dict]:
        out = []
        for p in paths:
            try:
                r = self._lf.get_facial_attributes_image(
                    p, device=self.device, temp_dir=self._temp_dir,
                    weights_download_dir=self._weights_dir)
            except Exception:   # "No face landmarks" + any per-image failure → skip, don't kill run
                out.append({"no_face": True})
                continue
            expr = r.get("facial_expression")
            out.append({
                "logits8": self._one_hot(expr),
                "extras": {"facial_expression": expr,
                           "action_units": r.get("detected_aus", {}),
                           "au_intensity": r.get("au_intensities", {}),
                           "gaze": {k: r[k] for k in ("gaze_yaw", "gaze_pitch") if k in r},
                           "head_pose": {k: r[k] for k in ("pitch", "yaw", "roll") if k in r}},
                "no_face": False,
            })
        return out


@register("libreface_fancrop")
class LibreFaceFanCrop(LibreFace):
    """LibreFace fed the SHARED FAN crop instead of aligning from the raw image.

    LibreFace is the only model that self-aligns end-to-end (MediaPipe FaceMesh), while
    OpenFace 3.0 and the bbox models receive a shared FAN-landmark crop. Both preprocessing variants
    are reported, since a mixed setup supports
    neither the "each system as shipped" nor the "fully controlled crop" reading of a
    model-agnostic claim. This class is LibreFace's controlled-crop arm; the base class is
    its as-shipped arm.

    The FAN crop replaces the raw image as LibreFace's input; LibreFace still runs its own
    MediaPipe alignment inside that crop, exactly as the other models still run their own
    resize/normalise inside the shared crop. So this isolates FRAMING, which is the variable
    under dispute, not alignment method.

    FAN landmarks come from the on-mount cache the rest of the harness already populated, so
    no FAN forward pass is needed. Images with no cached landmarks are reported no_face
    rather than silently falling back to self-detection, which would reintroduce the mix.
    """

    self_detect = True
    MARGIN = 0.2   # matches OpenFace3.margin, the other shared-crop consumer

    _CANDIDATE_DATASETS = ("cafe", "nimh_chefs", "childefes", "rafd", "liris_cse", "emoreact")

    def __init__(self, device: str | None = None):
        super().__init__(device=device)
        from ..paths import dataset_cache_dir
        from ..eval.runner import LANDMARKS_FAN_SUBDIR
        self._lm_dirs = [(d, dataset_cache_dir(d, LANDMARKS_FAN_SUBDIR))
                         for d in self._CANDIDATE_DATASETS]
        # v2: crops cut from the collision-free landmark cache (v1 used basename-keyed lms)
        self._crop_dir = _aligned_cache_dir().parent / "fancrop_for_libreface_v2"
        self._crop_dir.mkdir(parents=True, exist_ok=True)

    def _landmarks(self, path):
        """Cached FAN-68 landmarks. infer_paths gets no dataset key, so we try each
        child dataset's collision-free key (basenames are NOT unique: video frames)."""
        import json
        from ..paths import sample_cache_key
        for key, d in self._lm_dirs:
            cp = d / f"{sample_cache_key(path, key)}.json"
            if cp.exists():
                v = json.loads(cp.read_text())
                return None if v is None else np.array(v, np.float32)
        return None

    def infer_paths(self, paths: list[str]) -> list[dict]:
        from PIL import Image
        out = []
        for p in paths:
            lm = self._landmarks(p)
            if lm is None:
                out.append({"no_face": True, "extras": {"crop": "fan", "landmarks": False}})
                continue
            crop_path = self._crop_dir / f"{_cache_key(str(p))}.png"
            if not crop_path.exists():
                img = Image.open(p).convert("RGB")
                x1, y1 = lm.min(0)
                x2, y2 = lm.max(0)
                mx, my = self.MARGIN * (x2 - x1), self.MARGIN * (y2 - y1)
                W, H = img.size
                img.crop((max(0, x1 - mx), max(0, y1 - my),
                          min(W, x2 + mx), min(H, y2 + my))).save(crop_path)
            try:
                r = self._lf.get_facial_attributes_image(
                    str(crop_path), device=self.device, temp_dir=self._temp_dir,
                    weights_download_dir=self._weights_dir)
            except Exception:
                out.append({"no_face": True, "extras": {"crop": "fan", "landmarks": True}})
                continue
            expr = r.get("facial_expression")
            out.append({
                "logits8": self._one_hot(expr),
                "extras": {"facial_expression": expr,
                           "action_units": r.get("detected_aus", {}),
                           "au_intensity": r.get("au_intensities", {}),
                           "gaze": {k: r[k] for k in ("gaze_yaw", "gaze_pitch") if k in r},
                           "head_pose": {k: r[k] for k in ("pitch", "yaw", "roll") if k in r},
                           "crop": "fan"},
                "no_face": False,
            })
        return out
