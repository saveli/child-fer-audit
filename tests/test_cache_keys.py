"""Regression test for the FAN/detection cache-key bug (see README, Correction).

The old caches were keyed by the frame's file NAME, and the frame extractor writes
`<cache>/frames/<clip>/f{idx}_{pct}.jpg`, so frames of different clips with the same index
shared one cache entry (one clip's landmarks were used for another clip's face).

    python -m pytest tests/test_cache_keys.py      # or: python tests/test_cache_keys.py
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _keys(root: Path, cache: Path | None):
    os.environ["CHILDAFFECT_DATA_ROOT"] = str(root)
    if cache is None:
        os.environ.pop("CHILDAFFECT_CACHE_ROOT", None)
    else:
        os.environ["CHILDAFFECT_CACHE_ROOT"] = str(cache)
    from childaffect.paths import dataset_cache_dir, dataset_path, sample_cache_key
    out = []
    for ds in ("liris_cse", "emoreact"):
        frames = dataset_cache_dir(ds, "frames")
        frame = "f64_68" + ".jpg"                  # extractor naming f{idx}_{pct}.jpg
        a, b = frames / "clip_a" / frame, frames / "clip_b" / frame   # synthetic clip names
        assert a.name == b.name
        out.append((sample_cache_key(a, ds), sample_cache_key(b, ds)))
        img = dataset_path(ds) / "x" / "img.jpg"            # under the dataset root
        out.append((sample_cache_key(img, ds),
                    sample_cache_key(dataset_path(ds) / "y" / "img.jpg", ds)))
    return out


def test_same_basename_different_clip_gets_different_key():
    saved = {k: os.environ.get(k) for k in ("CHILDAFFECT_DATA_ROOT", "CHILDAFFECT_CACHE_ROOT")}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for cache in (None, Path(tmp) / "cache"):        # beside the data / private root
                for ka, kb in _keys(Path(tmp) / "data", cache):
                    assert ka != kb, (ka, kb)
                    assert "/" not in ka and "/" not in kb   # flat file stems
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_same_basename_different_clip_gets_different_key()
    print("ok: frames with the same basename in different clips get different cache keys")
