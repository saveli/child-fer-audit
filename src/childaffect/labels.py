"""Canonical label space + per-dataset emotion mappings.

Everything is normalized to the **AffectNet 8-class** taxonomy so an
AffectNet-pretrained model can be scored across datasets with one label space.

Datasets that lack a class are simply scored on the classes they have; map a raw
label to ``None`` to drop it from evaluation.
"""

# AffectNet 8-class canonical indices.
AFFECTNET8 = {
    "neutral": 0,
    "happy": 1,
    "sad": 2,
    "surprise": 3,
    "fear": 4,
    "disgust": 5,
    "anger": 6,
    "contempt": 7,
}
IDX_TO_NAME = {v: k for k, v in AFFECTNET8.items()}

# Vocabulary aliases so model wrappers can declare their native class names in
# whatever spelling the package uses (happiness/sadness/angry/...) without each
# wrapper hand-mapping to the canonical AffectNet-8 names.
_CANON_ALIASES = {
    "happiness": "happy", "happines": "happy",
    "sadness": "sad",
    "angry": "anger", "anger": "anger",
    "surprised": "surprise", "surprise": "surprise",
    "fearful": "fear", "afraid": "fear", "fear": "fear",
    "disgusted": "disgust", "disgust": "disgust",
    "contemptuous": "contempt", "contempt": "contempt",
    "neutrality": "neutral", "neutral": "neutral",
    "happy": "happy", "sad": "sad",
}


def canon_name(name: str) -> str:
    """Normalize a model/dataset class token to a canonical AffectNet-8 name.

    Returns the lowercased token unchanged if no alias applies (so unknown tokens
    surface as-is rather than silently mapping to the wrong class).
    """
    t = name.strip().lower()
    return _CANON_ALIASES.get(t, t)

# ── Per-dataset raw-token → canonical-name maps ───────────────────────────────
# Keys are lowercased raw labels as they appear in filenames/metadata.
# Verify each against the dataset's paper before trusting (see CHECKLIST.md).

CAFE = {  # LoBue & Thrasher 2015: 6 emotions + neutral
    "happy": "happy", "sad": "sad", "surprise": "surprise", "surprised": "surprise",
    "fear": "fear", "fearful": "fear", "disgust": "disgust", "disgusted": "disgust",
    "angry": "anger", "anger": "anger", "neutral": "neutral",
}

RAFD = {  # Radboud — tokens are exactly AffectNet-8
    "happy": "happy", "sad": "sad", "surprised": "surprise", "fearful": "fear",
    "disgusted": "disgust", "angry": "anger", "contemptuous": "contempt",
    "neutral": "neutral",
}

NIMH_CHEFS = {  # Egger 2011 — dir names: Afraid/Angry/Happy/Neutral/Sad (no disgust/surprise/contempt)
    "afraid": "fear", "angry": "anger", "happy": "happy",
    "neutral": "neutral", "sad": "sad",
}

CHILDEFES = {  # Negrão 2021 — 8 emotions + neutral; filename token is last field
    "happiness": "happy", "happy": "happy", "sadness": "sad", "sad": "sad",
    "surprise": "surprise", "fear": "fear", "disgust": "disgust",
    "anger": "anger", "angry": "anger", "contempt": "contempt",
    "neutrality": "neutral", "neutral": "neutral",
}

EMOREACT = {  # Nojavanasghari 2016 — released labels are 8 affect STATES + continuous valence.
    # Only 4 overlap AffectNet-8; the complex states have no mapping → None (dropped from 8-class eval).
    # NOTE: EmoReact has NO neutral/sad/anger/contempt class → poor fit for 8-class accuracy;
    # better suited to valence prediction. Use mainly as a valence benchmark.
    "happiness": "happy", "surprise": "surprise", "disgust": "disgust", "fear": "fear",
    "curiosity": None, "uncertainty": None, "excitement": None, "frustration": None,
}

LIRIS_CSE = {  # Khan 2019 — 6 base, NO neutral label (neutral only as clip-start phase).
    # 'anger' has exactly 1 clip (drop). 'confusing' + blended labels exist (handle/drop separately).
    "happy": "happy", "sad": "sad", "surprise": "surprise", "fear": "fear",
    "disgust": "disgust", "anger": "anger", "angry": "anger",
    "confusing": None,
}

DATASET_MAPS = {
    "cafe": CAFE, "rafd": RAFD, "nimh_chefs": NIMH_CHEFS,
    "childefes": CHILDEFES, "emoreact": EMOREACT, "liris_cse": LIRIS_CSE,
}


def to_affectnet8(dataset: str, raw_label: str):
    """Map a raw dataset label to an AffectNet-8 index, or None to drop it."""
    name = DATASET_MAPS[dataset].get(raw_label.strip().lower())
    return None if name is None else AFFECTNET8[name]
