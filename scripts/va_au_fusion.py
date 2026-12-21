"""AU-fusion check: does the AU channel carry cross-domain V/A the expression posterior misses?

Stage b/d showed no post-hoc V/A map (probs->V/A or features->V/A, native OR fine-tuned feats)
beats the native head (ABAW valence .375). Open question: the models emit
ACTION UNITS — AUs are FACS-grounded and arguably more domain-stable than raw features, so does
fusing them help? This script trains V/A maps from three inputs and compares cross-domain (ABAW):

    expr        : EmotiEffLib 8-class posterior (probs)         ~ the stage-b route
    au          : OpenFace3 8-dim AU vector
    expr+au     : the fusion (16-d)

Train on AffectNet (clean adult V/A), test in-domain (AffectNet held) + cross-domain (ABAW).
Ridge(alpha=10), CCC — identical map protocol to diag_va_channel.py. Bar = native head .375/.295.

If expr+au valence-CCC climbs toward/past .375 -> the AU channel is the missing V/A carrier
(scale it up: full AffectNet-train, LibreFace's 12 AU + intensity). If flat -> AU predictions are
themselves too cross-domain-noisy to help; one honest negative sentence, V/A stays future work.

Two passes per frame (each model its own crop), aligned by sample (skip if either detector fails).
Extracted arrays cached to outputs/feats/va_au_<dataset>.npz so the fit is re-runnable for free.

Run (GPU):
    PYTHONPATH=src:scripts python scripts/va_au_fusion.py --n_per_class 1500 --abaw_cap 20000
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


def extract(ef, of, samples, dataset, chunk=256):
    """Run EmotiEffLib (expr probs) + OpenFace3 (AU) on each frame; keep frames where BOTH
    detectors fire (alignment). Returns probs[N,8], au[N,8], valence[N], arousal[N]."""
    from PIL import Image
    P, A, V, Ar = [], [], [], []
    buf_ef, buf_of, vv, aa = [], [], [], []

    def flush():
        if not buf_ef:
            return
        ep = ef.predict(buf_ef)
        op = of.predict(buf_of)
        logits8 = np.asarray(ep["logits8"], np.float32)
        P.append(_softmax(logits8))
        A.append(np.asarray([e["au"] for e in op["extras"]], np.float32))
        V.extend(vv); Ar.extend(aa)
        buf_ef.clear(); buf_of.clear(); vv.clear(); aa.clear()

    for i, s in enumerate(samples):
        try:
            img = _load_rgb(s.path)
        except OSError:
            continue
        try:
            d_ef = _detection_for(ef, s.path, dataset, img, None, s.meta)
            d_of = _detection_for(of, s.path, dataset, img, None, s.meta)
        except Exception:
            continue
        if d_ef is None or d_of is None:
            continue
        v = s.valence if s.valence is not None else float("nan")
        a = (s.meta or {}).get("arousal_true", float("nan"))
        if not (np.isfinite(v) or np.isfinite(a)):
            continue
        try:
            c_ef = ef.preprocess(Image.fromarray(img), d_ef)
            c_of = of.preprocess(Image.fromarray(img), d_of)
        except Exception:
            continue
        buf_ef.append(c_ef); buf_of.append(c_of); vv.append(v); aa.append(a)
        if len(buf_ef) >= chunk:
            flush()
        if (i + 1) % 2000 == 0:
            print(f"  {dataset}: {i+1}/{len(samples)} scanned, {sum(len(x) for x in P)} kept",
                  flush=True)
    flush()
    if not P:
        return (np.empty((0, 8)), np.empty((0, 8)), np.empty(0), np.empty(0))
    return (np.concatenate(P), np.concatenate(A),
            np.asarray(V, np.float64), np.asarray(Ar, np.float64))


def get(ef, of, dataset, samples, det_key):
    f = FEATS / f"va_au_{dataset}.npz"
    if f.exists():
        d = np.load(f)
        print(f"[cache] {dataset}: {d['probs'].shape[0]} frames")
        return d["probs"], d["au"], d["valence"], d["arousal"]
    print(f"[extract] {dataset}: {len(samples)} samples (det_key={det_key})")
    probs, au, v, a = extract(ef, of, samples, det_key)
    FEATS.mkdir(parents=True, exist_ok=True)
    np.savez(f, probs=probs, au=au, valence=v, arousal=a)
    print(f"[saved] {dataset}: {probs.shape[0]} frames -> {f}")
    return probs, au, v, a


def fit_eval(N, A):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    Pn, AUn, Vn, Arn = N
    Pa, AUa, Va, Ara = A
    # standardise AU (probs already 0..1); split AffectNet 70/30 for the in-domain check
    sc = StandardScaler().fit(AUn)
    AUn_s, AUa_s = sc.transform(AUn), sc.transform(AUa)
    reps = {
        "expr":    (Pn, Pa),
        "au":      (AUn_s, AUa_s),
        "expr+au": (np.hstack([Pn, AUn_s]), np.hstack([Pa, AUa_s])),
    }
    rng = np.random.RandomState(0)
    tr = rng.rand(len(Vn)) < 0.7
    print(f"\n== expr / au / expr+au -> V/A (Ridge a=10, CCC) | train AffectNet n={tr.sum()} ==")
    print(f"{'route':9} {'axis':8} {'AN-in':>7} {'ABAW':>7}")
    for axis, yn, ya in (("valence", Vn, Va), ("arousal", Arn, Ara)):
        mn = np.isfinite(yn); ma = np.isfinite(ya)
        for name, (Rn, Ra) in reps.items():
            trm = tr & mn
            reg = Ridge(alpha=10.0).fit(Rn[trm], yn[trm])
            c_in = ccc(yn[~tr & mn], reg.predict(Rn[~tr & mn]))
            c_ab = ccc(ya[ma], reg.predict(Ra[ma])) if ma.any() else float("nan")
            print(f"{name:9} {axis:8} {c_in:7.3f} {c_ab:7.3f}")
    print("\nbar: native head ABAW v.375/a.295 | stage-b/d best post-hoc valence ~.27")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr_model", default="emotiefflib")
    ap.add_argument("--au_model", default="openface3")
    ap.add_argument("--n_per_class", type=int, default=1500)
    ap.add_argument("--abaw_cap", type=int, default=20000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ef = load_model(args.expr_model, device=args.device)
    of = load_model(args.au_model, device=args.device)

    an_tr = affectnet_train_samples(n_per_class=args.n_per_class)
    abaw = _samples("abaw")
    if args.abaw_cap and len(abaw) > args.abaw_cap:
        rng = np.random.RandomState(0)
        abaw = [abaw[i] for i in sorted(rng.choice(len(abaw), args.abaw_cap, replace=False))]

    N = get(ef, of, "affectnet_train", an_tr, det_key="affectnet")
    A = get(ef, of, "abaw", abaw, det_key="abaw")
    fit_eval(N, A)


if __name__ == "__main__":
    main()
