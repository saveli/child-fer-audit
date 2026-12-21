"""RaFD — Radboud Faces Database (Langner et al. 2010), CHILD subset.

Mount:  <root>/images/   (8040 .jpg flat). We use ONLY the child models.
Filename: Rafd{cam}_{id}_{ethnicity}_{gender}_{emotion}_{gaze}.jpg
  e.g. Rafd090_<id>_Kid_female_angry_frontal.jpg
CHILD subset: ethnicity == "Kid" → 10 child models. By default we take the canonical
  frontal view: camera Rafd090 + gaze 'frontal' = 10 kids × 8 emotions = 80 imgs.
  cfg.extra: camera (default "090"), gaze (default "frontal"), or set to None to include all.
Labels: labels.RAFD (tokens already == AffectNet-8). Demographics: gender (all "Kid"
  ethnicity; ages not provided). subject_id = model id.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..labels import to_affectnet8
from .base import ChildAffectDataset

_RE = re.compile(
    r"^Rafd(?P<cam>\d+)_(?P<id>\d+)_(?P<eth>\w+)_(?P<gender>\w+)_(?P<emotion>\w+)_(?P<gaze>\w+)$"
)


class RaFD(ChildAffectDataset):
    key = "rafd"

    def _index(self) -> list[Path]:
        cam = self.cfg.extra.get("camera", "090")     # frontal camera; None = all
        gaze = self.cfg.extra.get("gaze", "frontal")  # frontal gaze; None = all
        recs = []
        for f in sorted((self.cfg.root / "images").glob("*.jpg")):
            m = _RE.match(f.stem)
            if not m or m["eth"] != "Kid":            # child models only
                continue
            if cam is not None and m["cam"] != cam:
                continue
            if gaze is not None and m["gaze"] != gaze:
                continue
            recs.append(f)
        return recs

    def _parse(self, record: Path) -> dict:
        m = _RE.match(record.stem)
        return {
            "path": record.as_posix(),
            "label": to_affectnet8(self.key, m["emotion"]),
            "raw_label": m["emotion"],
            "dataset": self.key,
            "subject_id": m["id"],
            "meta": {"gender": _norm_gender(m["gender"]), "gaze": m["gaze"],
                     "camera": m["cam"]},
        }


def _norm_gender(g):
    return {"female": "F", "male": "M"}.get(g.strip().lower(), g)
