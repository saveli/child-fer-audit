"""CAFE — Child Affective Facial Expression set (LoBue & Thrasher 2015).

Mount:  <root>/The_Child_Affective_Facial_Expression_(CAFE)_set/
Images: 1192 .jpg at sessions/session_*/<emotion>_<modelid>.jpg
  emotion tokens: angry[open], disgust|disgustwithtongue, fearful[open], happy[open],
  neutral[open], sad[open], surprise. 'open' = open-mouth variant (meta.mouth_open).
Manifest CSV (same set dir) joins on file_name == filename stem → demographics:
  participant-1-{gender,race,age_years,id,ethnicity}.
Labels: labels.CAFE (→ AffectNet-8). Demographics: age (2-8), gender, race. No valence/arousal.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..labels import to_affectnet8
from .base import ChildAffectDataset

_VARIANT_RE = re.compile(r"(open|withtongue)$")


def _base_emotion(token: str) -> tuple[str, bool]:
    """'angryopen' → ('angry', True); 'disgustwithtongue' → ('disgust', True)."""
    m = _VARIANT_RE.search(token)
    return (_VARIANT_RE.sub("", token), bool(m))


class CAFE(ChildAffectDataset):
    key = "cafe"

    def _index(self) -> list[Path]:
        import pandas as pd
        set_dir = self.cfg.root / "The_Child_Affective_Facial_Expression_(CAFE)_set"
        csv = next(set_dir.glob("*.csv"), None)
        if csv is None:
            raise FileNotFoundError(f"no CAFE metadata CSV in {set_dir}")
        df = pd.read_csv(csv)
        self._meta = {
            r["file_name"]: {
                "gender": _norm_gender(r.get("participant-1-gender")),
                "race": r.get("participant-1-race"),
                "age": _age_int(r.get("participant-1-age_years")),
                "subject_id": r.get("participant-1-id"),
            }
            for _, r in df.iterrows()
        }
        return sorted((set_dir / "sessions").rglob("*.jpg"))

    def _parse(self, record: Path) -> dict:
        stem = record.stem                       # e.g. angryopen_<modelid>
        token, modelid = stem.split("_", 1)
        emotion, mouth_open = _base_emotion(token)
        m = self._meta.get(stem, {})
        return {
            "path": record.as_posix(),
            "label": to_affectnet8(self.key, emotion),
            "raw_label": emotion,
            "dataset": self.key,
            "subject_id": m.get("subject_id") or modelid,
            "meta": {"gender": m.get("gender"), "race": m.get("race"),
                     "age": m.get("age"), "mouth_open": mouth_open},
        }


def _norm_gender(g):
    if not isinstance(g, str):
        return None
    return {"female": "F", "male": "M"}.get(g.strip().lower(), g)


def _age_int(a):
    try:
        return int(round(float(a)))
    except (TypeError, ValueError):
        return None
