"""AffectNet-pretrained model wrappers (baseline).

Common interface (see base.AffectModel):
    detect (shared, cached) → model.preprocess(img, det) → model.predict(batch)
    → {"logits8": [N,8], "valence"?: [N], "arousal"?: [N]} → remap → AffectNet-8 order.

Implemented: EmoNet8 (upstream face-analysis/emonet, gives valence+arousal).
Deferred:    HSEmotion (enet_b0/b2), POSTER++, DDAMFN — add as registry entries.
See README section 2 for the model table.
"""

from .base import AffectModel, Detection, REGISTRY, load_model, register
from . import emonet8        # noqa: F401  registers "emonet8"
from . import emotiefflib_b0  # noqa: F401  registers "emotiefflib"
from . import ddamfn          # noqa: F401  registers "ddamfn"
from . import openface3       # noqa: F401  registers "openface3"
from . import libreface       # noqa: F401  registers "libreface"

__all__ = ["AffectModel", "Detection", "REGISTRY", "load_model", "register"]
