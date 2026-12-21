"""Pseudonymous, recomputable sample and participant keys for the public release.

The released per-sample files never contain file names, native subject IDs or labels. Rows
are keyed by content hashes that anyone holding a licensed copy of a dataset can recompute
(``scripts/join_local.py``). A hash cannot be inverted, but it is a content FINGERPRINT: anyone
who obtains a byte-identical copy of a file elsewhere can hash it and link it to its rows.

  sample_key  = sha256(bytes of the source file)[:16]  (hex)
                image datasets: the image file itself;
                video datasets (LIRIS-CSE, EmoReact, Aff-Wild2/ABAW): the SOURCE VIDEO file,
                with the frame number in a separate ``frame_idx`` column.
  subject_key = sha256(",".join(sorted(set(sample_keys of that participant))))[:12]
                participants as defined by the dataset loaders (``subject_id``);
                empty where a dataset has no identity labels (AffectNet) or none was used
                (ABAW).

``frame_idx``: LIRIS-CSE / EmoReact frames are cached as ``f{idx}_{pct}.jpg`` by
``scripts/extract_frames.py``; ``frame_idx`` is ``idx`` (0-based decoder frame index).
ABAW frames are the official ``images_aligned/<video>/<NNNNN>.jpg`` crops; ``frame_idx`` is
``NNNNN`` (1-based), suffixed ``L``/``R`` for the two-person videos whose crops are released
as ``<video>_left`` / ``<video>_right``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .paths import dataset_path

SAMPLE_KEY_LEN = 16
SUBJECT_KEY_LEN = 12
VIDEO_DATASETS = ("liris_cse", "emoreact", "abaw")
NO_SUBJECT_DATASETS = ("affectnet_val", "abaw")

_VIDEO_DIRS = {  # dataset -> (subdir under the dataset root, video extensions)
    "liris_cse": ("LIRISChildrenSpontaneousFacialExpressionVideoDatabase/videos_208",
                  (".mp4", ".avi")),
    "emoreact": ("EmoReact_V_1.0/EmoReact_V_1.0/Data", (".mp4",)),
    "abaw": ("videos", (".mp4", ".avi")),
}


def file_sha256(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def subject_key(sample_keys) -> str:
    ks = sorted(set(sample_keys))
    return hashlib.sha256(",".join(ks).encode()).hexdigest()[:SUBJECT_KEY_LEN]


class HashCache:
    """sha256 per file, memoised on (abs path, size, mtime) in an optional JSON file.

    The cache file holds absolute local paths, so it must live OUTSIDE any release tree."""

    def __init__(self, cache_file: str | os.PathLike | None = None):
        self.file = Path(cache_file).expanduser() if cache_file else None
        self.db = {}
        if self.file and self.file.exists():
            self.db = json.loads(self.file.read_text())
        self._dirty = 0

    def sha256(self, path) -> str:
        p = os.path.abspath(path)
        st = os.stat(p)
        sig = f"{st.st_size}:{int(st.st_mtime)}"
        hit = self.db.get(p)
        if hit and hit[0] == sig:
            return hit[1]
        h = file_sha256(p)
        self.db[p] = [sig, h]
        self._dirty += 1
        if self._dirty >= 500:
            self.save()
        return h

    def sample_key(self, path) -> str:
        return self.sha256(path)[:SAMPLE_KEY_LEN]

    def save(self):
        if self.file and self._dirty:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.db))
            tmp.replace(self.file)
            self._dirty = 0


class SourceResolver:
    """Map a per-sample path (image, or cached video frame) to (source file, frame_idx)."""

    def __init__(self):
        self._videos = {}

    def _video_index(self, ds: str) -> dict:
        if ds not in self._videos:
            sub, exts = _VIDEO_DIRS[ds]
            base = dataset_path(ds) / sub
            idx = {}
            for root, _, files in os.walk(base):
                for fn in files:
                    stem, ext = os.path.splitext(fn)
                    if ext.lower() in exts:
                        if stem in idx:
                            raise ValueError(f"{ds}: duplicate video stem {stem!r}")
                        idx[stem] = Path(root) / fn
            self._videos[ds] = idx
        return self._videos[ds]

    def resolve(self, ds: str, path: str) -> tuple[Path | None, str]:
        """-> (source file or None if it cannot be located, frame_idx string or "")."""
        p = Path(path)
        if ds not in VIDEO_DATASETS:
            return (p if p.exists() else None), ""
        clip = p.parent.name
        if ds == "abaw":
            side = ""
            for suf, tag in (("_left", "L"), ("_right", "R")):
                if clip.endswith(suf):
                    clip, side = clip[: -len(suf)], tag
            frame = f"{int(p.stem)}{side}"
        else:
            frame = str(int(p.stem.split("_")[0].lstrip("f")))   # f{idx}_{pct}
        return self._video_index(ds).get(clip), frame


def key_samples(ds: str, samples, hasher: HashCache, resolver: SourceResolver | None = None):
    """Key a list of samples (objects with ``.path`` and ``.subject``) of dataset ``ds``.

    Returns (per_path, subject_keys, missing):
      per_path      {path: (sample_key, frame_idx, subject_key or "")}
      subject_keys  {native subject id: subject_key}   (stays local, never released)
      missing       [paths whose source file could not be located]
    """
    resolver = resolver or SourceResolver()
    keyed, missing, by_subj = {}, [], {}
    for s in samples:
        src, frame = resolver.resolve(ds, s.path)
        if src is None:
            missing.append(s.path)
            continue
        k = hasher.sample_key(src)
        keyed[s.path] = (k, frame, s.subject)
        if s.subject is not None and ds not in NO_SUBJECT_DATASETS:
            by_subj.setdefault(str(s.subject), set()).add(k)
    hasher.save()
    skeys = {sub: subject_key(ks) for sub, ks in by_subj.items()}
    per_path = {p: (k, f, skeys.get(str(sub), "") if sub is not None else "")
                for p, (k, f, sub) in keyed.items()}
    return per_path, skeys, missing


# ── dataset registry (CPU-only; mirrors scripts/eval_model.py::load_samples) ──────────────
from collections import namedtuple  # noqa: E402

KeySample = namedtuple("KeySample", "path label raw_label meta valence subject")

LOADERS = {  # release dataset name -> (loader key, module, class, config extra)
    "cafe": ("cafe", "cafe", "CAFE", None),
    "childefes": ("childefes", "childefes", "ChildEFES", None),
    "nimh_chefs": ("nimh_chefs", "nimh_chefs", "NIMHChEFS", None),
    "rafd": ("rafd", "rafd", "RaFD", None),
    "liris_cse": ("liris_cse", "liris_cse", "LirisCSE", None),
    "emoreact": ("emoreact", "emoreact", "EmoReact", None),
    "abaw": ("abaw", "abaw", "ABAW", None),
    "affectnet_val": ("affectnet", "affectnet", "AffectNet", {"subset": "val", "cleaned": False}),
}


def load_samples(name: str) -> list:
    """Samples of a release dataset in loader order, as KeySample tuples.

    LIRIS-CSE: the paper uses the late-window frames (``CHILDAFFECT_LIRIS_FRAMES_SUBDIR=
    frames_late``, written by ``scripts/extract_frames.py --dataset liris_cse --lo 0.75 --hi 0.98
    --subdir frames_late``); set that env var before calling."""
    import importlib
    from .datasets import make_config
    key, mod, cls, extra = LOADERS[name]
    Cls = getattr(importlib.import_module(f"childaffect.datasets.{mod}"), cls)
    ds = Cls(make_config(key, **({"extra": extra} if extra else {})))
    out = []
    for r in ds.records:
        s = ds._parse(r)
        meta = s["meta"]
        if name == "affectnet_val":      # as written by scripts/eval_affectnet.py
            meta = {k: v for k, v in meta.items() if k != "landmarks_fan"}
            bb = meta.get("bbox_fan")
            meta["bbox_fan"] = bb.tolist() if hasattr(bb, "tolist") else bb
            meta["arousal_true"] = s.get("arousal")
        out.append(KeySample(s["path"], s["label"], s["raw_label"], meta,
                             s.get("valence"), s.get("subject_id")))
    return out



# ── paper split definitions (membership is NOT released; rebuilt locally) ─────────────────
# Number of participants per child dataset in the paper's frozen-feature caches. The seeded
# stage_a_robust splits share one RandomState across the four datasets in this order, and a
# shuffle consumes randomness by list LENGTH only, so a licensee missing one dataset can still
# rebuild the others' splits exactly.
SPLIT_DATASETS = ["cafe", "childefes", "nimh_chefs", "rafd"]
SPLIT_SIZES = {"cafe": 154, "childefes": 34, "nimh_chefs": 59, "rafd": 10}
SPLIT_FRAC = 0.3
N_SEEDS = 10


def split_subjects(samples) -> list:
    """Participants a split is drawn over: native IDs of labelled samples, sorted as strings."""
    return sorted({str(s.subject) for s in samples if s.label is not None and s.subject is not None})


def paper_splits(samples_by_ds: dict) -> dict:
    """Every participant split used in the paper, as native IDs: {ds: {scheme: {name: test}}}.

      deterministic        sorted IDs, last 30% test (improve_ab.py,
                           linear_probe.py, adult_probe.py seed 0)
      stage_a_robust/seed_k  stage_a_robust.split_child, np.random.RandomState(k) shared across
                           SPLIT_DATASETS in order; shuffle sorted IDs, first 30% test
      adult_probe/seed_k   (cafe, k=1..9) adult_probe.py: np.random.default_rng(k).choice(
                           sorted IDs, n_test, replace=False)
    Datasets absent from ``samples_by_ds`` are skipped (their rng draws are still consumed
    using SPLIT_SIZES). Train = all other participants of the dataset."""
    import numpy as np
    uniq = {d: split_subjects(s) for d, s in samples_by_ds.items()}
    for d, u in uniq.items():
        if len(u) != SPLIT_SIZES[d]:
            raise ValueError(f"{d}: {len(u)} participants locally, paper used {SPLIT_SIZES[d]}")
    nt = {d: max(1, int(SPLIT_SIZES[d] * SPLIT_FRAC)) for d in SPLIT_DATASETS}
    out = {d: {"deterministic": {"test": u[-nt[d]:]}, "stage_a_robust": {}} for d, u in uniq.items()}
    for seed in range(N_SEEDS):
        rng = np.random.RandomState(seed)
        for d in SPLIT_DATASETS:
            lst = list(uniq[d]) if d in uniq else list(range(SPLIT_SIZES[d]))
            rng.shuffle(lst)
            if d in uniq:
                out[d]["stage_a_robust"][f"seed_{seed}"] = {"test": lst[:nt[d]]}
    if "cafe" in uniq:
        out["cafe"]["adult_probe"] = {}
        for seed in range(1, N_SEEDS):
            rng = np.random.default_rng(seed)
            te = rng.choice(uniq["cafe"], size=nt["cafe"], replace=False).tolist()
            out["cafe"]["adult_probe"][f"seed_{seed}"] = {"test": te}
    for d, schemes in out.items():
        allp = set(uniq[d])
        for sch in schemes.values():
            for sp in (sch.values() if "test" not in sch else [sch]):
                sp["test"] = sorted(map(str, sp["test"]))
                sp["train"] = sorted(allp - set(sp["test"]))
    return out


# ── adult_probe AffectNet draws (membership is NOT released; rebuilt locally) ─────────────
AN_PER_CLASS = 6000          # scripts/improve_ab.py::affectnet_train_samples default


def affectnet_train_sample(n_per_class: int = AN_PER_CLASS) -> list:
    """(path, label) of the class-balanced AffectNet manual-train sample, in the exact order of
    scripts/improve_ab.py::affectnet_train_samples (the frozen-feature cache order). CPU only."""
    import csv as _csv
    import numpy as np
    root = dataset_path("affectnet")
    rows_by_cls = {c: [] for c in range(8)}
    with open(root / "Manually_Annotated_file_lists" / "training.csv") as f:
        r = _csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 9:
                continue
            try:
                expr = int(row[6])
            except ValueError:
                continue
            if expr not in rows_by_cls or len(rows_by_cls[expr]) >= n_per_class * 3:
                continue
            rows_by_cls[expr].append(row)
    rng = np.random.default_rng(0)
    out = []
    for c, rows in rows_by_cls.items():
        for i in rng.permutation(len(rows))[:n_per_class]:
            out.append(((root / "Manually_Annotated_Images" / rows[i][0]).as_posix(), c))
    rng.shuffle(out)
    return out


def adult_probe_draws(cafe_samples, an_train, an_val, seeds=range(1, N_SEEDS)) -> dict:
    """AffectNet images drawn by the adult arm of scripts/adult_probe.py, per seed.

    ``cafe_samples``: CAFE loader samples (all labelled, loader order = feature-cache order);
    ``an_train`` / ``an_val``: (path, label) lists in feature-cache order, i.e. the
    affectnet_train_sample() list and the AffectNet-val loader list minus the images the model
    could not encode (for the 4 shared-crop models: the val row(s) with no_face=1; for
    LibreFace: images without a MediaPipe crop). Returns {seed: {"train": [...], "test": [...]}}
    of image paths. Seed 0 (class-matched to the deterministic CAFE split) is included only if
    asked for."""
    import numpy as np
    lab = [s for s in cafe_samples if s.label is not None]
    yc = np.array([s.label for s in lab])
    sc = np.array([str(s.subject) for s in lab])
    uniq = sorted(set(sc.tolist()))
    n_test = max(1, int(len(uniq) * SPLIT_FRAC))
    classes = sorted(set(yc.tolist()))
    ytr_all = np.array([y for _, y in an_train]); yva_all = np.array([y for _, y in an_val])
    tr_keep = np.flatnonzero(np.isin(ytr_all, classes)); va_keep = np.flatnonzero(np.isin(yva_all, classes))
    ytr, yva = ytr_all[tr_keep], yva_all[va_keep]

    def counts(y):
        c, n = np.unique(y, return_counts=True)
        return dict(zip(c.tolist(), n.tolist()))

    def matched(y, want, rng):           # == adult_probe.sample_matched
        idx = []
        for cls, k in want.items():
            pool = np.flatnonzero(y == cls)
            if len(pool):
                idx.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
        return np.concatenate(idx) if idx else np.array([], dtype=int)

    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        test = (set(uniq[-n_test:]) if seed == 0
                else set(rng.choice(uniq, size=n_test, replace=False).tolist()))
        te = np.array([s in test for s in sc])
        i_tr = matched(ytr, counts(yc[~te]), rng)
        i_te = matched(yva, counts(yc[te]), rng)
        out[seed] = {"train": [an_train[i][0] for i in tr_keep[i_tr]],
                     "test": [an_val[i][0] for i in va_keep[i_te]]}
    return out
