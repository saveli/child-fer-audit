"""ChildEFES — Child Emotion Facial Expression Set (Negrão et al. 2021).

Mount:  <root>/ChildEFES com termo/   (mixed photo + video; THIS loader = photos only)
Filename: {stimID}_{pid}_{gender}_{ethnicity?}_{method}_{type}_{age}_{emotion}.jpg
  e.g. <stim>_<pid>_<gender>_<ethnicity>_<method>_photo_<age>_<emotion>.jpg
  Quirks: ethnicity field sometimes MISSING (7 fields); 'angry'→anger; trailing ' (1)'
  duplicate marker; indd/in/pos method variants. Parse anchored from the right.
Labels: labels.CHILDEFES (→ AffectNet-8). Demographics: gender, ethnicity, age (decimal).
Videos (.mp4) are not used.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..labels import to_affectnet8
from .base import ChildAffectDataset

_AGE_RE = re.compile(r"^\d+\.\d+$")
_DUP_RE = re.compile(r"\s*\(\d+\)$")
_METHOD_TYPE = {"ind", "indd", "in", "posed", "pos", "photo", "video"}


class ChildEFES(ChildAffectDataset):
    key = "childefes"

    def _index(self) -> list[Path]:
        root = self.cfg.root / "ChildEFES com termo"
        if not root.exists():
            root = self.cfg.root
        return sorted(p for p in root.rglob("*.jpg"))

    def _parse(self, record: Path) -> dict:
        stem = record.stem
        toks = stem.split("_")
        emotion = _DUP_RE.sub("", toks[-1]).strip().lower()      # last field, drop ' (1)'
        age = next((float(t) for t in toks if _AGE_RE.match(t)), None)
        stim = toks[0]
        pid = toks[1] if len(toks) > 1 else stim
        gender = _norm_gender(toks[2]) if len(toks) > 2 else None
        # ethnicity = 4th field only if it's not a method/type token (it's omitted in some files)
        ethnicity = toks[3] if len(toks) > 3 and toks[3].lower() not in _METHOD_TYPE else None
        return {
            "path": record.as_posix(),
            "label": to_affectnet8(self.key, emotion),
            "raw_label": emotion,
            "dataset": self.key,
            "subject_id": pid,
            "meta": {"gender": gender, "ethnicity": ethnicity,
                     "age": int(round(age)) if age is not None else None},
        }


def _norm_gender(g):
    return {"male": "M", "fem": "F", "female": "F"}.get(g.strip().lower(), g)
