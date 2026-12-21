"""LIRIS-CSE (Khan et al. 2019) — spontaneous child video. IMAGE-via-frames loader.

Operates on apex frames pre-extracted by `scripts/extract_frames.py --dataset liris_cse`
(cached at <mount>/.childaffect/frames/<clipstem>/f*.jpg). Each frame = one sample,
labelled by its clip's emotion. Run the extractor before using this loader.

Clip stem: S{subj}_{emotion}[_k]  e.g. S<k>_happy_<n>, S<k>_happy.
  Normalize typos (suprise/surpsrise → surprise). Blends (two emotion tokens, e.g.
  Happy_surprise, fear_surpsrise) are skipped while indexing. 'confusing' clips are indexed but
  get label None (labels.LIRIS_CSE maps 'confusing' to None), so they are not scored.
Labels: labels.LIRIS_CSE (6 base, no neutral). Demographics: age + sex per subject (xlsx).
"""

from __future__ import annotations

from pathlib import Path

from ..labels import to_affectnet8
from ..paths import dataset_cache_dir
from .base import ChildAffectDataset

_XLSX = "summaryParticipansts.xlsx"   # (sic) file name as shipped with LIRIS-CSE


def _load_subjects(root: Path) -> dict:
    """subject -> (age, sex, recording condition), read from the dataset's own participant
    sheet (shipped with LIRIS-CSE; dataset root or one folder below). Licensed metadata
    is never copied into this code. Missing sheet -> {} (meta fields become None)."""
    hits = [p for p in [root / _XLSX, *sorted(root.glob(f"*/{_XLSX}"))] if p.exists()]
    if not hits:
        return {}
    import pandas as pd
    df = pd.read_excel(hits[0], header=None)
    out, cols = {}, None
    for row in df.itertuples(index=False):
        vals = ["" if pd.isna(v) else str(v).strip() for v in row]
        if cols is None:
            if "Sr. No" in vals:
                cols = {name: vals.index(name) for name in ("Sr. No", "Age", "Sex",
                                                            "Recording Conditions")}
            continue
        sid = vals[cols["Sr. No"]]
        if not sid.startswith("S"):
            continue
        age = vals[cols["Age"]]
        out[sid] = (int(float(age)) if age else None, vals[cols["Sex"]] or None,
                    vals[cols["Recording Conditions"]].lower() or None)
    return out


_EMO_FIX = {"suprise": "surprise", "surpsrise": "surprise"}
_EMO_SET = {"happy", "sad", "surprise", "fear", "disgust", "anger", "angry"}


def _emotion_from_stem(stem: str):
    """Return canonical-ish emotion token, or None for blends/unknown."""
    toks = stem.split("_")
    if len(toks) < 2:
        return None
    emo = _EMO_FIX.get(toks[1].lower(), toks[1].lower())
    # blend: a second emotion word among the remaining tokens
    if any(_EMO_FIX.get(t.lower(), t.lower()) in _EMO_SET for t in toks[2:]):
        return None
    return emo


class LirisCSE(ChildAffectDataset):
    key = "liris_cse"

    def _index(self) -> list[Path]:
        import os
        frames_root = dataset_cache_dir(self.key,
                                        os.environ.get("CHILDAFFECT_LIRIS_FRAMES_SUBDIR", "frames"))
        if not frames_root.exists():
            raise FileNotFoundError(
                f"no frames at {frames_root}. Run: python scripts/extract_frames.py --dataset liris_cse"
            )
        recs = []
        for clip_dir in sorted(frames_root.iterdir()):
            if not clip_dir.is_dir():
                continue
            if _emotion_from_stem(clip_dir.name) is None:   # blend/confusing/unknown
                continue
            recs.extend(sorted(clip_dir.glob("f*.jpg")))
        return recs

    def _parse(self, record: Path) -> dict:
        clip = record.parent.name
        subj = clip.split("_")[0]
        emo = _emotion_from_stem(clip)
        if not hasattr(self, "_subjects"):
            self._subjects = _load_subjects(self.cfg.root)
        age, sex, cond = self._subjects.get(subj, (None, None, None))
        # frame percent encoded in filename f{idx}_{pct}.jpg
        pct = int(record.stem.split("_")[-1]) if "_" in record.stem else None
        return {
            "path": record.as_posix(),
            "label": to_affectnet8(self.key, emo) if emo else None,
            "raw_label": emo,
            "dataset": self.key,
            "subject_id": subj,
            "meta": {"age": age, "sex": sex, "condition": cond, "clip": clip, "frame_pct": pct},
        }
