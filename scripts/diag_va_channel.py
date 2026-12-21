"""Diagnostic: does the 8-class channel carry valence/arousal intensity?

Tests Q1 (logits retain intensity via confidence?) and separates capacity vs domain.
Train three V/A maps on AffectNet (cached frozen feats + V/A labels), test in-domain
(AffectNet held-out) AND cross-domain (ABAW adult, EmoReact child):
  - features -> V/A   (1280->2, full capacity ~ native head)
  - logits   -> V/A   (8->2, raw decision_function; retains confidence)
  - probs    -> V/A   (8->2, softmax)
  - logits(MLP) -> V/A (8->2 nonlinear, in case 8->2 linear underfits)

If logits->V/A ~ features->V/A IN-DOMAIN -> 8 numbers DO carry intensity (capacity fine),
and any cross-domain gap is a domain problem (-> c/d), not a bottleneck.
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "external" / "emonet"))
from childaffect.paths import output_root  # noqa: E402
import numpy as np

FEATS = output_root() / "feats"


def load(model, ds):
    d = np.load(FEATS / f"{model}_{ds}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def ccc(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    m = np.isfinite(t) & np.isfinite(p)
    t, p = t[m], p[m]
    if len(t) < 2:
        return float("nan")
    return float(2 * np.cov(t, p)[0, 1] / (t.var() + p.var() + (t.mean() - p.mean())**2 + 1e-9))


def main():
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "emotiefflib"
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    A = load(model, "abaw")           # adult cross-domain
    E = load(model, "emoreact")       # child
    N = load(model, "affectnet")      # train source (has V/A + labels)

    # split AffectNet 50/50 for in-domain test
    n = len(N["label"]); tr = np.arange(n) % 2 == 0; te = ~tr
    lab_ok = N["label"] >= 0
    trm, tem = tr & lab_ok, te & lab_ok

    # expression head on AffectNet-train (clean logits, NOT class-balanced)
    scf = StandardScaler().fit(N["X"][trm])
    head = LogisticRegression(max_iter=3000).fit(scf.transform(N["X"][trm]), N["label"][trm])

    def logits(d):  return head.decision_function(scf.transform(d["X"]))
    def probs(d):   return head.predict_proba(scf.transform(d["X"]))
    def feats(d):   return scf.transform(d["X"])

    targets = {"valence": "valence", "arousal": "arousal"}
    reps = {"features": feats, "logits": logits, "probs": probs}

    print(f"== V/A channel diagnostic | {model} ==")
    print(f"{'rep':10s} {'target':8s} {'AffN-in':>8s} {'ABAW':>8s} {'EmoReact':>8s}")
    for rep_name, rep in reps.items():
        Rtr = rep({"X": N["X"][trm]})
        for tname, tkey in targets.items():
            y = N[tkey][trm]
            m = np.isfinite(y)
            reg = Ridge(alpha=10.0).fit(Rtr[m], y[m])
            a_in = ccc(N[tkey][tem], reg.predict(rep({"X": N["X"][tem]})))
            a_ab = ccc(A[tkey], reg.predict(rep(A))) if np.isfinite(A[tkey]).any() else float("nan")
            a_em = ccc(E[tkey], reg.predict(rep(E))) if np.isfinite(E[tkey]).any() else float("nan")
            print(f"{rep_name:10s} {tname:8s} {a_in:8.3f} {a_ab:8.3f} {a_em:8.3f}")
    # nonlinear logits->V/A (does 8->2 linear underfit?)
    Ltr = logits({"X": N["X"][trm]})
    for tname, tkey in targets.items():
        y = N[tkey][trm]; m = np.isfinite(y)
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                           early_stopping=True).fit(Ltr[m], y[m])
        a_in = ccc(N[tkey][tem], mlp.predict(logits({"X": N["X"][tem]})))
        a_ab = ccc(A[tkey], mlp.predict(logits(A))) if np.isfinite(A[tkey]).any() else float("nan")
        a_em = ccc(E[tkey], mlp.predict(logits(E))) if np.isfinite(E[tkey]).any() else float("nan")
        print(f"{'logitsMLP':10s} {tname:8s} {a_in:8.3f} {a_ab:8.3f} {a_em:8.3f}")


if __name__ == "__main__":
    main()
