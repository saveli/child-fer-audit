"""Per-dataset dataloaders. Images first; video datasets deferred."""

from ..paths import dataset_cache_dir, dataset_path
from .base import ChildAffectDataset, DatasetConfig

__all__ = ["ChildAffectDataset", "DatasetConfig", "make_config"]


def make_config(key: str, **overrides) -> DatasetConfig:
    """Build a DatasetConfig with the per-user resolved root + SHARED crop cache.

    `make_config("rafd")` → root=<data_root>/Radboud-Faces,
    cache_dir=<mount>/Radboud-Faces/.childaffect/crops (shared across users).
    Override any field via kwargs.
    """
    defaults = dict(
        root=dataset_path(key),
        cache_dir=dataset_cache_dir(key, "crops"),
    )
    defaults.update(overrides)
    return DatasetConfig(**defaults)
