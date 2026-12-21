"""Linear probe: is the child-FER gap in the HEAD or the FEATURES?

Freeze a model's backbone, extract embeddings for a child dataset, train ONLY a linear
classifier on a PARTICIPANT-DISJOINT train split, evaluate on held-out subjects. Compare
to the model's zero-shot accuracy on the SAME held-out subjects.

  probe ≫ zero-shot  → features already encode child expressions; the adult-AffectNet head
                       was the bottleneck (cheap fix: refit the head).
  probe ≈ zero-shot  → the representation itself misses child expressions (need fine-tuning).

Participant-disjoint (split by subject_id) so we measure generalization to NEW children,
not memorized identities. Start: EmotiEffLib on CAFE (clean `extract_features`).

Run:  python scripts/linear_probe.py --model emotiefflib --dataset cafe
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
import torch

from childaffect.eval.runner import _load_rgb, _detection_for
from childaffect.models import load_model
from eval_model import load_samples

torch.backends.cudnn.enabled = False


def extract_features(model, samples, dataset, device, batch=128):
    """Per-sample embedding via model.preprocess → model.features (its own crop).
    Returns (X, y, subjects) over samples with a usable label + detected face."""
    from PIL import Image
    items, idx = [], []
    for i, s in enumerate(samples):
        if s.label is None:
            continue
        img_np = _load_rgb(s.path)
        det = _detection_for(model, s.path, dataset, img_np, None, s.meta)
        if det is None:
            continue
        try:
            items.append(model.preprocess(Image.fromarray(img_np), det))
            idx.append(i)
        except Exception:
            continue
    embs = [model.features(items[j:j + batch]) for j in range(0, len(items), batch)]
    X = np.concatenate(embs) if embs else np.empty((0, 0))
    y = np.array([samples[i].label for i in idx])
    subs = np.array([samples[i].subject for i in idx])
    return X, y, subs


def extract_features_paths(model, samples):
    """Path-based route for models whose API self-aligns from file paths (LibreFace:
    MediaPipe FaceMesh, no pre-cropped item). Returns (X, y, subjects) over labelled
    samples with a detected face (features_paths emits None where alignment fails)."""
    valid = [s for s in samples if s.label is not None]
    feats = model.features_paths([s.path for s in valid])
    X, y, subs = [], [], []
    for s, f in zip(valid, feats):
        if f is not None:
            X.append(np.asarray(f).ravel()); y.append(s.label); subs.append(s.subject)
    return np.array(X), np.array(y), np.array(subs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--dataset", default="cafe")
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    samples = load_samples(args.dataset)
    model = load_model(args.model, device=args.device)
    print(f"{args.dataset}: {len(samples)} samples | probing {args.model}")

    if hasattr(model, "features") and callable(getattr(model, "features")):
        X, y, subs = extract_features(model, samples, args.dataset, args.device)
    else:  # LibreFace etc.: only a path-based, self-aligning feature API
        X, y, subs = extract_features_paths(model, samples)
    print(f"features {X.shape} | classes {sorted(set(y.tolist()))} | subjects {len(set(subs))}")

    # participant-disjoint split (deterministic: sort subjects, take last frac as test)
    uniq = sorted(set(subs))
    n_test = max(1, int(len(uniq) * args.test_frac))
    test_subj = set(uniq[-n_test:])
    tr = np.array([s not in test_subj for s in subs])
    te = ~tr
    print(f"train {tr.sum()} imgs / {len(uniq)-n_test} subj | test {te.sum()} imgs / {n_test} subj")

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(X[tr]), y[tr])
    pp = clf.predict(sc.transform(X[te]))
    probe_acc = accuracy_score(y[te], pp)
    probe_bal = balanced_accuracy_score(y[te], pp)

    # zero-shot on the SAME test subjects (from saved predictions, matched by path)
    import json
    zs = {}
    for line in (output_root() / "predictions" / f"{args.model}_{args.dataset}.jsonl").open():
        r = json.loads(line)
        if not r["no_face"] and r["true_label"] is not None:
            zs[r["path"]] = (r["true_label"], r["pred_label"])
    test_paths = [samples[i].path for i in range(len(samples))
                  if samples[i].label is not None and samples[i].subject in test_subj]
    zt = [zs[p] for p in test_paths if p in zs]
    zacc = np.mean([t == p for t, p in zt]) if zt else float("nan")

    print(f"\n== {args.model} on {args.dataset} (participant-disjoint test) ==")
    print(f"zero-shot acc : {zacc:.3f}")
    print(f"linear-probe  : {probe_acc:.3f}  (balanced {probe_bal:.3f})")
    print(f"Δ probe-zeroshot: {probe_acc - zacc:+.3f}")
    print("→ features good, head was bottleneck" if probe_acc - zacc > 0.05
          else "→ representation-limited (probe doesn't help much)")


if __name__ == "__main__":
    main()
