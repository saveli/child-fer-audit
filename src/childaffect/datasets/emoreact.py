"""EmoReact (Nojavanasghari et al. 2016) — child reaction VIDEO. Frames + VALENCE.

Operates on frames from `scripts/extract_frames.py --dataset emoreact`
(<mount>/.childaffect/frames/<clipstem>/f*.jpg). Run the extractor first.

Labels are CLIP-level: 8 binary affect-state presences + continuous valence (1-7).
Only 4 states map to AffectNet-8, so this is a **valence benchmark**, not 8-class:
`label` is None; the target is `valence`, rescaled (1-7)→[-1,1] as (v-4)/3 to match
EmoNet's valence range. Presence vector kept in meta. EmoReact ships NO demographics.

Alignment: within each split, the k-th row of {split}_labels.text (9 cols: curiosity,
uncertainty,excitement,happiness,surprise,disgust,fear,frustration,valence) corresponds
to the k-th SORTED filename in Data/{Split}/ (== condition.txt order). Mapping by real
filenames avoids fragile prefix reconstruction.
"""

from __future__ import annotations

from pathlib import Path

from ..paths import dataset_cache_dir
from .base import ChildAffectDataset

_STATES = ["curiosity", "uncertainty", "excitement", "happiness",
           "surprise", "disgust", "fear", "frustration"]
_SPLITS = [("Train", "train"), ("Test", "test"), ("Validation", "val")]


def _clip_labels(base: Path) -> dict:
    """clip stem -> {valence, presence, split} via sorted real filenames ↔ label rows."""
    ldir = base / "Labels"
    out = {}
    for split_dir, split_key in _SPLITS:
        rows = ldir.joinpath(f"{split_key}_labels.text").read_text().splitlines()
        files = sorted((base / "Data" / split_dir).glob("*.mp4"))
        if len(files) != len(rows):
            raise ValueError(f"EmoReact {split_key}: {len(files)} files vs {len(rows)} label rows")
        for f, row in zip(files, rows):
            vals = row.split(",")
            out[f.stem] = {
                "valence": float(vals[8]), "split": split_key,
                "presence": {st: int(float(vals[i])) for i, st in enumerate(_STATES)},
            }
    return out


class EmoReact(ChildAffectDataset):
    key = "emoreact"

    def _index(self) -> list[Path]:
        frames_root = dataset_cache_dir(self.key, "frames")
        if not frames_root.exists():
            raise FileNotFoundError(
                f"no frames at {frames_root}. Run: python scripts/extract_frames.py --dataset emoreact"
            )
        base = self.cfg.root / "EmoReact_V_1.0" / "EmoReact_V_1.0"
        self._labels = _clip_labels(base)
        recs = []
        for clip_dir in sorted(frames_root.iterdir()):
            if clip_dir.is_dir() and clip_dir.name in self._labels:
                recs.extend(sorted(clip_dir.glob("f*.jpg")))
        return recs

    def _parse(self, record: Path) -> dict:
        clip = record.parent.name
        lab = self._labels[clip]
        return {
            "path": record.as_posix(),
            "label": None,                                  # multi-label → no single class
            "raw_label": None,
            "dataset": self.key,
            "subject_id": clip,                             # no real identity shipped
            "valence": (lab["valence"] - 4.0) / 3.0,        # 1-7 → [-1,1]
            "meta": {"split": lab["split"], "clip": clip,
                     "presence": lab["presence"]},
        }
