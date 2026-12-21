"""ABAW (Aff-Wild2, 5th challenge) — adult in-the-wild VIDEO, the cross-domain V/A holdout.

Pre-aligned face crops ship with the data → no FAN extraction. Per-frame valence/arousal
in [-1,1] (our convention, no rescale), official train/val splits. Used as the OVERALL
adult V/A holdout for method-selection — age mix irrelevant
for that role; child-specific V/A stays EmoReact's job.

Layout (`<mount>/ABAW/5th/`):
  VA_Estimation_Challenge/{Train,Validation}_Set/<video>.txt   header `valence,arousal`,
        then one line per video frame. Invalid frames are `-5`.
  images_aligned/<video>/<frame:05d>.jpg                       crops named by FRAME NUMBER
        (gapped — no-face frames have no crop). So txt data-line i ↔ {i:05d}.jpg.

Default subset = val (Validation_Set); test labels are not released. `stride` subsamples
frames (adjacent video frames are near-identical) — default 5.

Also on disk (not loaded here): AU_Detection_Challenge (12 AUs, overlaps 65/76 VA videos)
and EXPR_Classification_Challenge (8-cat, ~disjoint from VA) — add later as needed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .base import ChildAffectDataset


def _retry_io(fn, attempts=5, delay=1.0):
    """Retry a mount-touching call past transient CIFS/NFS drops (Errno 112 'Host is down',
    EIO, ESTALE) — the data mount may be network-backed and flaky under load."""
    for k in range(attempts):
        try:
            return fn()
        except OSError:
            if k == attempts - 1:
                raise
            time.sleep(delay * (k + 1))


class ABAW(ChildAffectDataset):
    key = "abaw"

    def _index(self) -> list:
        subset = self.cfg.extra.get("subset", "val")
        stride = int(self.cfg.extra.get("stride", 5))
        split = {"val": "Validation_Set", "train": "Train_Set"}[subset]
        va_dir = self.cfg.root / "VA_Estimation_Challenge" / split
        aligned = self.cfg.root / "images_aligned"
        recs = []
        for txt in sorted(va_dir.glob("*.txt")):
            video = txt.stem
            lines = _retry_io(txt.read_text).splitlines()[1:]   # drop `valence,arousal` header
            # One directory listing per video (retry-resilient) instead of a per-frame exists()
            # stat — ~190 mount ops total, not tens of thousands. Same record set.
            vdir = aligned / video
            try:
                present = set(_retry_io(lambda: os.listdir(vdir)))
            except OSError:
                continue                                # video crops absent entirely
            for i, line in enumerate(lines, start=1):  # frame number = 1-based line index
                if i % stride:                          # subsample
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    v, a = (float(x) for x in line.split(","))
                except ValueError:
                    continue
                if v <= -5 or a <= -5:                  # invalid frame
                    continue
                fname = f"{i:05d}.jpg"
                if fname not in present:                # no face detected that frame
                    continue
                recs.append(((vdir / fname).as_posix(), v, a, video))
        return recs

    def _parse(self, record) -> dict:
        path, v, a, video = record
        return {
            "path": path,
            "label": None,                              # VA track has no expression label
            "raw_label": None,
            "dataset": self.key,
            "subject_id": video,
            "valence": float(v),
            "meta": {"clip": video, "arousal_true": float(a), "precropped": True},
        }
