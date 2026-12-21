"""Backwards-compatible shim → `eval_model.py --model emonet8`.

The EmoNet-specific eval logic was generalised into childaffect.eval (runner +
metrics) so every model runs one path. This wrapper preserves the old CLI
(`python scripts/eval_emonet.py --dataset <key>`) and serves as the EmoNet
regression gate: it must reproduce the published per-dataset numbers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_model

if __name__ == "__main__":
    # inject --model emonet8 if the caller didn't name a model
    if "--model" not in sys.argv:
        sys.argv += ["--model", "emonet8"]
    eval_model.main()
