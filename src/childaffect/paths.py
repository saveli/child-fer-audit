"""Per-user path resolution.

Nothing in the harness hard-codes a machine-specific path. Every location is resolved with
this precedence:

  1. an environment variable (``CHILDAFFECT_DATA_ROOT``, ``CHILDAFFECT_CACHE_ROOT``, ...)
  2. ``config.yaml`` at the repo root (or the file named by ``CHILDAFFECT_CONFIG``);
     copy ``config.example.yaml`` and edit it. ``configs/local.yaml`` is still read as a
     legacy fallback.
  3. a built-in default (``DEFAULT_DATA_ROOT`` for the data root; repo-relative defaults
     for outputs and model weights).

Config keys and their env vars (see ``SETTINGS``):

  data_root       CHILDAFFECT_DATA_ROOT        folder holding CAFE/, Radboud-Faces/, ...
  cache_root      CHILDAFFECT_CACHE_ROOT       shared derived artefacts (frames, crops, feats)
  output_root     CHILDAFFECT_OUTPUT_ROOT      run outputs (predictions/, results/)
  emonet_repo     CHILDAFFECT_EMONET_REPO      clone of face-analysis/emonet
  emonet_weights  CHILDAFFECT_EMONET_WEIGHTS   emonet_8.pth
  ddamfn_weights  CHILDAFFECT_DDAMFN_WEIGHTS   DDAMFN++ AffectNet-8 checkpoint
  openface3_weights CHILDAFFECT_OPENFACE3_WEIGHTS  folder with MTL_backbone.pth
  libreface_dir   CHILDAFFECT_LIBREFACE_DIR    LibreFace weights + MediaPipe landmarker

Dataset keys map to on-disk folder names via ``DATASET_DIRS`` (the folder names differ from
our keys, e.g. ``rafd`` -> ``Radboud-Faces``).
"""

from __future__ import annotations

import os
from pathlib import Path

# Fallback data root when neither the env var nor a config file sets one. None means
# "must be configured" (data_root() then raises with instructions).
DEFAULT_DATA_ROOT: Path | None = None
REPO_ROOT = Path(__file__).resolve().parents[2]
_LEGACY_CONFIG = REPO_ROOT / "configs" / "local.yaml"

SETTINGS = {  # config key -> env var
    "data_root": "CHILDAFFECT_DATA_ROOT",
    "cache_root": "CHILDAFFECT_CACHE_ROOT",
    "output_root": "CHILDAFFECT_OUTPUT_ROOT",
    "emonet_repo": "CHILDAFFECT_EMONET_REPO",
    "emonet_weights": "CHILDAFFECT_EMONET_WEIGHTS",
    "ddamfn_weights": "CHILDAFFECT_DDAMFN_WEIGHTS",
    "openface3_weights": "CHILDAFFECT_OPENFACE3_WEIGHTS",
    "libreface_dir": "CHILDAFFECT_LIBREFACE_DIR",
}

# dataset key → mount subdirectory name
DATASET_DIRS = {
    "cafe": "CAFE",
    "childefes": "ChildEFES",
    "rafd": "Radboud-Faces",
    "nimh_chefs": "NIMH-ChEFS",
    "emoreact": "EmoReact",
    "liris_cse": "LIRIS-CSE",
    # model assets (for baselines / finetune)
    "affectnet": "AffectNet",
    "emonet": "EmoNet",
    # adult in-the-wild V/A (+AU/EXPR) — cross-domain holdout for the V/A work
    "abaw": "ABAW/5th",
}


def _config_files() -> list[Path]:
    env = os.environ.get("CHILDAFFECT_CONFIG")
    files = [Path(env).expanduser()] if env else [REPO_ROOT / "config.yaml"]
    return files + [_LEGACY_CONFIG]


def _read_key(cfg: Path, key: str) -> str | None:
    """Read a top-level key from a YAML file without a hard PyYAML dependency."""
    try:
        import yaml  # optional
        data = yaml.safe_load(cfg.read_text()) or {}
        val = data.get(key)
        return str(val) if val else None
    except ImportError:
        # minimal fallback parser: `key: value` lines, ignores comments/quotes
        for line in cfg.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line.startswith(f"{key}:"):
                return line.split(":", 1)[1].strip().strip("'\"") or None
    return None


def _from_local_config(key: str) -> str | None:
    for cfg in _config_files():
        if cfg.exists():
            val = _read_key(cfg, key)
            if val:
                return val
    return None


def setting(key: str) -> Path | None:
    """Resolve a path setting: env var, then config file, else None (caller's default)."""
    env = os.environ.get(SETTINGS[key])
    if env:
        return Path(env).expanduser()
    cfg = _from_local_config(key)
    if cfg:
        p = Path(cfg).expanduser()
        return p if p.is_absolute() else (REPO_ROOT / p)
    return None


def data_root() -> Path:
    """Resolve the datasets root for the current user (see module docstring)."""
    p = setting("data_root")
    if p is not None:
        return p
    if DEFAULT_DATA_ROOT is None:
        raise RuntimeError(
            "No data root configured. Set CHILDAFFECT_DATA_ROOT=/path/to/datasets or put "
            "`data_root: /path/to/datasets` in config.yaml (copy config.example.yaml).")
    return DEFAULT_DATA_ROOT


def dataset_path(key: str) -> Path:
    """Absolute path to a dataset/asset folder for the current user."""
    if key not in DATASET_DIRS:
        raise KeyError(f"unknown dataset key {key!r}; known: {sorted(DATASET_DIRS)}")
    p = data_root() / DATASET_DIRS[key]
    return p


def output_root() -> Path:
    """Where per-user RESULTS/checkpoints go. Env/config override, else repo-local ./outputs.

    NOTE: shared, reusable artifacts (face detections, aligned crops) do NOT go here —
    they live beside the data via `dataset_cache_dir()` so every user shares one copy.
    output_root is only for run-specific outputs.
    """
    p = setting("output_root")
    return p if p is not None else REPO_ROOT / "outputs"


def cache_root() -> Path | None:
    """Explicit shared-cache root (env/config), or None for the default beside the data."""
    return setting("cache_root")


def shared_cache_dir() -> Path:
    """Cross-dataset cache root: ``<cache_root>`` or ``<data_root>/.childaffect``."""
    c = cache_root()
    return c if c is not None else data_root() / ".childaffect"


def feats_dir() -> Path:
    """Frozen-feature cache (``<shared cache>/feats``) used by the probe/refit scripts."""
    return shared_cache_dir() / "feats"


def dataset_cache_dir(key: str, subdir: str | None = None) -> Path:
    """Shared cache dir for derived artifacts, BESIDE the data.

    Detections/crops are deterministic + identity-bearing → cache once, beside the data,
    so all users reuse them. Default location:
    ``<data_root>/<DatasetDir>/.childaffect/[subdir]``. With a cache root configured
    (``CHILDAFFECT_CACHE_ROOT`` / ``cache_root``) it is ``<root>/<key>/[subdir]``, for users
    whose data mount is read-only.
    """
    c = cache_root()
    base = (c / key) if c is not None else (dataset_path(key) / ".childaffect")
    return base if subdir is None else base / subdir


def sample_cache_key(path, key: str) -> str:
    """Collision-free per-image cache key (flat filename stem) for dataset `key`.

    The old caches keyed by ``Path(path).name`` alone, which collides for video frames
    (``frames/<clip>/f{idx}_{pct}.jpg`` share basenames across clips). Here the key is the
    path relative to the dataset's cache dir (frames live there) or, failing that, to the
    dataset root, with ``/`` flattened to ``__``; anything else falls back to
    ``sha1(abspath)``. Paths are NOT symlink-resolved, so a frames dir symlinked into a
    private cache root keys the same as it does on the mount.
    """
    import hashlib
    p = Path(os.path.abspath(Path(path).expanduser()))
    for base in (dataset_cache_dir(key), dataset_path(key)):
        base = Path(os.path.abspath(base))
        if p.is_relative_to(base):
            return p.relative_to(base).as_posix().replace("/", "__")
    return "sha1_" + hashlib.sha1(str(p).encode()).hexdigest()
