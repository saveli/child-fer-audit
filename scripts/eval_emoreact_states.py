"""EmoReact multi-label state detection — uses every model's logits, threshold-free.

EmoReact labels are PER-CLIP (8 binary affect-state presences + valence), not per-frame.
4 states map to AffectNet-8: happiness→happy, surprise, disgust, fear. We evaluate those
4 as a CLIP-LEVEL detection task that ANY 8-class model can do (no valence head needed):

  per-frame logits8 → softmax → mean over a clip's frames → clip probability per state.
  Score that clip probability against the binary clip presence with ROC-AUC + average
  precision (AP). Both are THRESHOLD-FREE ranking metrics — no cutoff is chosen; we just
  ask how well the model's probability for state X ranks present clips above absent ones.

This is a weak signal by construction (sampled frames, no per-frame labels, clip-level
target) — interpret like the valence CCC (~0.2), not like posed-image accuracy.

    python scripts/eval_emoreact_states.py --model emonet8
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from childaffect.eval.runner import run_model
from childaffect.models import load_model
from childaffect.paths import output_root

torch.backends.cudnn.enabled = False

# AffectNet-8 index per EmoReact state that maps (labels.EMOREACT).
MAPPED = {"happiness": 1, "surprise": 3, "fear": 4, "disgust": 5}


def _softmax(v):
    v = np.asarray(v, np.float32)
    v = np.where(np.isfinite(v), v, -1e9)   # -inf (un-emittable class) → huge negative
    e = np.exp(v - v.max())
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "scripts"))
    from eval_model import load_samples
    samples = load_samples("emoreact")
    print(f"emoreact: {len(samples)} frames | model={args.model} (multi-label state detection)")

    model = load_model(args.model, device=args.device)
    # mode='valence' keeps all frames (every emoreact frame has valence) and runs inference;
    # we only consume the per-frame logits8 here, not the valence head.
    res = run_model(model, samples, "emoreact", mode="valence",
                    batch_size=args.batch_size, device=args.device, limit=args.limit)

    # aggregate per-frame softmax probs → clip-mean prob vector; capture clip presence
    clip_probs = defaultdict(list)
    clip_presence = {}
    for r in res.records:
        if r["no_face"] or r["logits8"] is None:
            continue
        clip = r["meta"]["clip"]
        clip_probs[clip].append(_softmax([x if x is not None else -np.inf for x in r["logits8"]]))
        clip_presence[clip] = r["meta"]["presence"]
    clips = sorted(clip_probs)
    P = {c: np.mean(clip_probs[c], axis=0) for c in clips}   # clip → 8-vec mean prob
    print(f"clips with frames: {len(clips)} | no-face frames: {res.no_face}")

    per_state, aucs, aps = {}, [], []
    for state, idx in MAPPED.items():
        y_true = np.array([clip_presence[c][state] for c in clips])
        y_score = np.array([P[c][idx] for c in clips])
        pos = int(y_true.sum())
        if pos == 0 or pos == len(y_true):
            per_state[state] = {"AUC": None, "AP": None, "n_pos": pos, "n": len(y_true)}
            continue
        auc = float(roc_auc_score(y_true, y_score))
        apv = float(average_precision_score(y_true, y_score))
        base = pos / len(y_true)   # AP of a random ranker = positive rate
        per_state[state] = {"AUC": auc, "AP": apv, "AP_baseline": base,
                            "n_pos": pos, "n": len(y_true)}
        aucs.append(auc); aps.append(apv)
        print(f"  {state:10s} AUC {auc:.3f}  AP {apv:.3f} (base {base:.3f})  pos {pos}/{len(y_true)}")
    macro = {"AUC": float(np.mean(aucs)) if aucs else None,
             "AP": float(np.mean(aps)) if aps else None}
    print(f"  macro       AUC {macro['AUC']:.3f}  AP {macro['AP']:.3f}")

    out = {"model": args.model, "dataset": "emoreact", "task": "state_detection_clip",
           "n_clips": len(clips), "per_state": per_state, "macro": macro}
    p = output_root() / "results" / f"{args.model}_emoreact_states.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p}")


if __name__ == "__main__":
    main()
