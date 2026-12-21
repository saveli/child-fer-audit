"""Full-data ceiling for posterior->V/A: does the categorical-routed V/A map approach the native
head if trained on full-scale AffectNet, or does it asymptote below 0.375?

Sec 7 says closing the V/A gap "appears to require full-scale training of the posterior map."
This bounds that: extract EmotiEffLib's 8-class posterior over a LARGE AffectNet-train sample,
train Ridge(probs->V/A) on increasing training-set sizes, evaluate ABAW (fixed 20k hold-out, the
posterior+V/A cached by va_au_fusion.py). If valence-CCC keeps climbing toward 0.375, full-scale
training is the missing ingredient; if it flattens below, even unlimited adult data won't make the
post-hoc route match the jointly optimized native head -- a stronger, quantified negative.

Run (GPU for the AffectNet extraction; ABAW reuses va_au_abaw.npz):
    PYTHONPATH=src:scripts python scripts/va_fulldata.py --n_per_class 30000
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

from improve_ab import affectnet_train_samples, _samples, ccc
from childaffect.eval.runner import _load_rgb, _detection_for
from childaffect.models import load_model

FEATS = output_root() / "feats"


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def extract_probs(model, samples, det_key, chunk=256):
    """EmotiEffLib 8-class posterior + V/A targets per frame."""
    from PIL import Image
    P, V, Ar, buf, vv, aa = [], [], [], [], [], []

    def flush():
        if not buf:
            return
        out = model.predict(buf)
        P.append(_softmax(np.asarray(out["logits8"], np.float32)))
        V.extend(vv); Ar.extend(aa); buf.clear(); vv.clear(); aa.clear()

    for i, s in enumerate(samples):
        try:
            img = _load_rgb(s.path)
            det = _detection_for(model, s.path, det_key, img, None, s.meta)
        except Exception:
            continue
        if det is None:
            continue
        v = s.valence if s.valence is not None else float("nan")
        a = (s.meta or {}).get("arousal_true", float("nan"))
        if not (np.isfinite(v) or np.isfinite(a)):
            continue
        try:
            buf.append(model.preprocess(Image.fromarray(img), det))
        except Exception:
            continue
        vv.append(v); aa.append(a)
        if len(buf) >= chunk:
            flush()
        if (i + 1) % 10000 == 0:
            print(f"  {det_key}: {i+1}/{len(samples)}, {sum(len(x) for x in P)} kept", flush=True)
    flush()
    return (np.concatenate(P), np.asarray(V, np.float64), np.asarray(Ar, np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--n_per_class", type=int, default=30000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model = load_model(args.model, device=args.device)
    FEATS.mkdir(parents=True, exist_ok=True)

    # AffectNet-train posterior (big) -- cache keyed by size
    an_cache = FEATS / f"vafull_{args.model}_an{args.n_per_class}.npz"
    if an_cache.exists():
        d = np.load(an_cache); Pn, Vn, An = d["probs"], d["valence"], d["arousal"]
        print(f"[cache] AffectNet {Pn.shape[0]} frames")
    else:
        import os
        os.environ["CHILDAFFECT_AN_NPERCLASS"] = str(args.n_per_class)
        samples = affectnet_train_samples(n_per_class=args.n_per_class)
        print(f"[extract] AffectNet-train {len(samples)} samples")
        Pn, Vn, An = extract_probs(model, samples, "affectnet")
        np.savez(an_cache, probs=Pn, valence=Vn, arousal=An)
        print(f"[saved] {an_cache.name}: {Pn.shape[0]} frames")

    # ABAW hold-out: reuse va_au_abaw.npz (probs already EmotiEffLib posterior) if present
    abaw_npz = FEATS / "va_au_abaw.npz"
    if abaw_npz.exists():
        d = np.load(abaw_npz); Pa, Va, Aa = d["probs"], d["valence"], d["arousal"]
        print(f"[cache] ABAW {Pa.shape[0]} frames (from va_au)")
    else:
        abaw = _samples("abaw")
        rng = np.random.RandomState(0)
        if len(abaw) > 20000:
            abaw = [abaw[i] for i in sorted(rng.choice(len(abaw), 20000, replace=False))]
        Pa, Va, Aa = extract_probs(model, abaw, "abaw")

    from sklearn.linear_model import Ridge
    sizes = [2000, 8000, 30000, 80000, len(Vn)]
    sizes = sorted({min(s, len(Vn)) for s in sizes})
    print(f"\n== posterior->V/A vs train size (Ridge a=10, CCC) | ABAW n={len(Va)} ==")
    print(f"{'n_train':>8s} {'val-in':>7s} {'val-ABAW':>9s} {'aro-ABAW':>9s}")
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(Vn))
    for n in sizes:
        idx = perm[:n]
        mv = np.isfinite(Vn[idx]); ma = np.isfinite(An[idx])
        rv = Ridge(alpha=10.0).fit(Pn[idx][mv], Vn[idx][mv])
        ra = Ridge(alpha=10.0).fit(Pn[idx][ma], An[idx][ma])
        v_in = ccc(Vn[idx][mv], rv.predict(Pn[idx][mv]))
        v_ab = ccc(Va, rv.predict(Pa))
        a_ab = ccc(Aa, ra.predict(Pa))
        print(f"{n:8d} {v_in:7.3f} {v_ab:9.3f} {a_ab:9.3f}")
    print("bar: native head ABAW v.375/a.295 | AU fusion, va_au_fusion.py (n=8.4k) v.302")


if __name__ == "__main__":
    main()
