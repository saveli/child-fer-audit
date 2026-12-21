"""Shared dataset base.

Every dataset yields the same sample dict so eval code is dataset-agnostic:

    {
        "image":      Tensor[C,H,W],   # face-cropped, aligned, transformed
        "label":      int,             # AffectNet-8 index (see labels.py)
        "raw_label":  str,             # original dataset label (for debugging)
        "dataset":    str,             # dataset key
        "subject_id": str,             # participant id — REQUIRED for disjoint splits
        "path":       str,             # source file (never logged externally)
        "meta":       dict,            # age/gender/ethnicity/angle/gaze if available
    }

Subclasses implement ``_index()`` returning a list of raw records, and
``_parse(record)`` returning the sample dict (minus the image transform, which
the base applies). Face detection/alignment is a pluggable hook so all datasets
share one crop pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

try:  # torch is only needed to batch images; key/label/meta parsing runs without it
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    Dataset = object


@dataclass
class DatasetConfig:
    root: Path                       # <data_root>/<dataset dir>/
    image_size: int = 224
    face_crop: bool = True           # run detector+align (AffectNet models expect aligned faces)
    cache_dir: Path | None = None    # cache crops here (gitignored); skip if None
    drop_unmapped: bool = True       # drop samples whose label maps to None
    extra: dict = field(default_factory=dict)


class ChildAffectDataset(Dataset):
    key: str = "base"  # override per dataset

    def __init__(self, config: DatasetConfig, transform=None, face_aligner=None):
        self.cfg = config
        self.transform = transform
        self.face_aligner = face_aligner  # callable(PIL.Image) -> PIL.Image, or None
        self.records = self._index()

    # ── subclass hooks ────────────────────────────────────────────────────────
    def _index(self) -> list:
        raise NotImplementedError

    def _parse(self, record) -> dict:
        raise NotImplementedError

    # ── torch Dataset API ─────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        sample = self._parse(self.records[i])
        from PIL import Image
        img = Image.open(sample["path"]).convert("RGB")
        if self.cfg.face_crop and self.face_aligner is not None:
            img = self.face_aligner(img)
        if self.transform is not None:
            img = self.transform(img)
        sample["image"] = img
        return sample

    def subject_ids(self) -> list[str]:
        """All subject ids (for participant-disjoint splitting)."""
        return [self._parse(r)["subject_id"] for r in self.records]
