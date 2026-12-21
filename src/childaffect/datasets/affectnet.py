"""AffectNet (Mollahosseini et al. 2017) — adult-faces source/benchmark.

Not a children dataset; here as the model-training source + the baseline test set that
EmoNet reports on. Useful for sanity checks and as the finetune source.

Mount:  <data_root>/AffectNet/   with `{subset}_fullpath.pkl` + `{subset}/<folder>/<name>.jpg`.
pkl:    dict key=`folder/name.jpg` → {expression, valence, arousal, landmarks_fan (68,2),
        bbox_fan, yaw, pitch, roll, expression_correct, ...}.
Labels: expression 0-7 already == AffectNet-8 order (0 neutral … 7 contempt); 8=none,
        9=uncertain, 10=no-face are dropped. Has continuous valence + arousal.
Demographics: NONE (AffectNet ships no age/gender/ethnicity — see docs).
Precomputed FAN landmarks/bbox mean no face detection is needed.

NOTE: upstream EmoNet applies a stricter valence/arousal "cleaning" filter for its
reported numbers; that lives in scripts/reproduce_emonet_affectnet.py, not here. This
loader does the simple expression-range (+ optional expression_correct) filter.
"""

from __future__ import annotations

import pickle

import numpy as np

from ..labels import AFFECTNET8, IDX_TO_NAME
from .base import ChildAffectDataset

_VALID_EXPR = set(range(8))  # 0..7 = AffectNet-8


class AffectNet(ChildAffectDataset):
    key = "affectnet"

    def _index(self) -> list[str]:
        subset = self.cfg.extra.get("subset", "test")
        cleaned = self.cfg.extra.get("cleaned", True)
        self._subset = subset
        # Image base differs by subset: the `test` split is extracted into test/, but
        # `val` keys are relative to Manually_Annotated_Images/ (no val/ dir exists).
        default_base = "test" if subset == "test" else "Manually_Annotated_Images"
        self._image_base = self.cfg.extra.get("image_dir", default_base)
        with open(self.cfg.root / f"{subset}_fullpath.pkl", "rb") as f:
            self._data = pickle.load(f)
        keys = []
        for k, v in self._data.items():
            if k == "folder":
                continue
            if int(v["expression"]) not in _VALID_EXPR:
                continue
            if cleaned and not v.get("expression_correct", True):
                continue
            keys.append(k)
        return keys

    def _parse(self, key: str) -> dict:
        v = self._data[key]
        expr = int(v["expression"])
        lm = v.get("landmarks_fan")
        return {
            "path": (self.cfg.root / self._image_base / key).as_posix(),
            "label": AFFECTNET8[IDX_TO_NAME[expr]],   # identity 0..7
            "raw_label": IDX_TO_NAME[expr],
            "dataset": self.key,
            "subject_id": None,                       # AffectNet has no identity labels
            "valence": float(v["valence"]),
            "arousal": float(v["arousal"]),
            "meta": {
                "yaw": v.get("yaw"), "pitch": v.get("pitch"), "roll": v.get("roll"),
                "landmarks_fan": np.asarray(lm) if lm is not None else None,
                "bbox_fan": v.get("bbox_fan"),
            },
        }
