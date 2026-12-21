"""NIMH-ChEFS — NIMH Child Emotional Faces Picture Set (Egger et al. 2011).

Mount:  <root>/<Emotion>_<gaze>/   (dir-per-class)
        Emotions: Afraid, Angry, Happy, Neutral, Sad  (5; no disgust/surprise/contempt)
        Gaze: averted | direct
Filename: [F|M]{id}{Emo}{Gaze}_{stim}.jpg  e.g. F<id>HS_<stim>.jpg (Female, Happy, Straight)
  Emo letter H/F/A/N/S ; Gaze letter S=straight(direct) A=averted. Emotion+gaze are
  taken from the DIRECTORY name (robust); gender+id from the filename prefix.
Labels: labels.NIMH_CHEFS (→ AffectNet-8). No valence/arousal ground truth.
Demographics: gender (F/M) + gaze. Age range 10-17 (paper; not per-image on disk).
SKIP the stray unlabelled camera file `Afraid_averted/DSC_*.JPG`.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..labels import to_affectnet8
from .base import ChildAffectDataset

# emotion+gaze come from the directory; only gender+id needed from the filename prefix.
# Filenames have messy variants (extra `_k`/`-k` segments, `_` before the codes) so match the prefix only.
_DIR_RE = re.compile(r"^(?P<emotion>[A-Za-z]+)_(?P<gaze>averted|direct)$")
_FNAME_RE = re.compile(r"^(?P<gender>[FM])(?P<num>\d+)", re.IGNORECASE)


class NIMHChEFS(ChildAffectDataset):
    key = "nimh_chefs"

    def _index(self) -> list[Path]:
        records = []
        for d in sorted(self.cfg.root.iterdir()):
            if not d.is_dir() or not _DIR_RE.match(d.name):
                continue
            for f in sorted(d.glob("*.jpg")):
                if f.name.startswith("DSC"):        # stray camera file, no label
                    continue
                if not _FNAME_RE.match(f.name):
                    continue
                records.append(f)
        return records

    def _parse(self, record: Path) -> dict:
        m = _DIR_RE.match(record.parent.name)
        emotion, gaze = m["emotion"].lower(), m["gaze"]
        fm = _FNAME_RE.match(record.name)
        gender, num = fm["gender"].upper(), fm["num"]
        label = to_affectnet8(self.key, emotion)
        return {
            "path": record.as_posix(),
            "label": label,
            "raw_label": emotion,
            "dataset": self.key,
            "subject_id": f"{gender}{num}",
            "meta": {"gender": gender, "gaze": gaze},
        }
