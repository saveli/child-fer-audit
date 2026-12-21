"""AU26 leave-one-out + mouth/class partialling.

Sec 5 reports that the per-sample "fraction of the 5 models predicting surprise" correlates
with predicted AU26 (jaw drop): LibreFace rho=0.50, OpenFace 3.0 rho=0.49. Two objections
apply:

  (1) CIRCULARITY. The AU-producing model is itself one of the five voting on surprise, and
      its AU head may share a trunk with its expression head, so each correlation is partly
      a self-correlation. Two AU models agreeing does not fix this: both are adult-FER
      -adjacent, so their errors are correlated, and agreement is expected.

  (2) CONFOUNDING. The correlation does not separate "jaw-drop INTENSITY drives the surprise
      misfire" (the paper's claim, supported by the 0.07->0.21->0.51 tercile gradient) from
      "open-mouth faces get called surprise" (a weaker, already-known binary effect), nor
      from true-class composition.

So this script recomputes, for each AU source independently:

  base   - pooled 5-model surprise vote (reproduces the paper, with tie-corrected scipy)
  LOO    - surprise vote over the 4 models EXCLUDING the AU source  -> kills (1)
  +mouth - LOO, partialling out the binary mouth_open annotation    -> kills (2a)
  +class - LOO, partialling out true expression class (one-hot)     -> kills (2b)
  +both  - LOO, partialling out both

If rho survives LOO, the association is not self-correlation and the finding is STRONGER
than as published. If it survives mouth partialling, the intensity claim holds. If it
collapses there, the mechanism is the coarse binary and Sec 5 must be softened.

Partial correlation is computed Spearman-style: rank-transform, then residualise both
variables on the controls by least squares, then correlate the residuals.

Both this script and scripts/error_mechanism.py use tie-corrected ranks
(scipy.stats.spearmanr / rankdata).

CPU-only, reads outputs/predictions/*_cafe.jsonl only.
  PYTHONPATH=src python scripts/au_loo.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from scipy import stats

MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
SURPRISE = 3
# OpenFace 3.0 AU vector order, from the wrapper docstring (upstream demo2.py):
# [AU1, AU2, AU4, AU6, AU9, AU12, AU25, AU26]
OF_AU = {"au_26": 7, "au_25": 6}


def load(model):
    out = {}
    for line in (output_root() / "predictions" / f"{model}_cafe.jsonl").open():
        r = json.loads(line)
        if r["no_face"] or r["true_label"] is None:
            continue
        out[r["path"]] = r
    return out


def partial_spearman(x, y, controls=None):
    """Spearman rho of x,y after residualising the RANKS on `controls` (design matrix)."""
    rx = stats.rankdata(x).astype(float)
    ry = stats.rankdata(y).astype(float)
    if controls is None or controls.size == 0:
        rho, p = stats.spearmanr(x, y)
        return float(rho), float(p), len(x)
    C = np.column_stack([np.ones(len(rx)), controls])
    rx = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ry = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    rho, p = stats.pearsonr(rx, ry)  # Pearson on residualised ranks = partial Spearman
    return float(rho), float(p), len(x)


def terciles(au, sf):
    a = np.asarray(au, float)
    order = np.argsort(a)
    out = []
    for t in np.array_split(order, 3):
        out.append((float(a[t].mean()), float(np.asarray(sf, float)[t].mean())))
    return out


def main():
    data = {m: load(m) for m in MODELS}
    paths = [p for p in data["libreface"] if all(p in data[m] for m in MODELS)]
    print(f"CAFE samples with all 5 models scored: {len(paths)}\n")

    mouth = np.array([bool(data["libreface"][p]["meta"].get("mouth_open")) for p in paths],
                     dtype=float)
    true_cls = np.array([int(data["libreface"][p]["true_label"]) for p in paths])
    classes = sorted(set(true_cls.tolist()))
    onehot = np.column_stack([(true_cls == c).astype(float) for c in classes[:-1]])

    def vote(exclude=None):
        ms = [m for m in MODELS if m != exclude]
        return np.array([np.mean([data[m][p]["pred_label"] == SURPRISE for m in ms])
                         for p in paths])

    sources = {
        "LibreFace": ("libreface", {
            "au_26": np.array([data["libreface"][p]["extras"]["au_intensity"]
                               .get("au_26_intensity", 0.0) for p in paths]),
            "au_25": np.array([data["libreface"][p]["extras"]["au_intensity"]
                               .get("au_25_intensity", 0.0) for p in paths]),
        }),
        "OpenFace3": ("openface3", {
            k: np.array([data["openface3"][p]["extras"]["au"][i] for p in paths])
            for k, i in OF_AU.items()
        }),
    }

    results = {}
    print(f"{'source':<11}{'AU':<8}{'variant':<26}{'rho':>8}{'p':>11}")
    print("-" * 64)
    for name, (owner, aus) in sources.items():
        sf_base, sf_loo = vote(None), vote(owner)
        for au_name, au in aus.items():
            variants = {
                "base (pooled 5, published)": (sf_base, None),
                "LOO (4 models, no source)": (sf_loo, None),
                "LOO + partial mouth": (sf_loo, mouth[:, None]),
                "LOO + partial true class": (sf_loo, onehot),
                "LOO + partial mouth+class": (sf_loo, np.column_stack([mouth, onehot])),
            }
            for vname, (sf, ctrl) in variants.items():
                rho, p, n = partial_spearman(au, sf, ctrl)
                results[f"{name}|{au_name}|{vname}"] = dict(rho=rho, p=p, n=n)
                print(f"{name:<11}{au_name:<8}{vname:<26}{rho:>+8.3f}{p:>11.2e}")
            t = terciles(au, sf_loo)
            print(f"{'':<11}{'':<8}{'LOO terciles (int->rate)':<26}"
                  + "  ".join(f"{m:.2f}->{r:.2f}" for m, r in t))
        print()

    # Within open-mouth faces only: does intensity still grade the misfire?
    print("Within-stratum check (LOO vote), does AU26 intensity grade surprise INSIDE each "
          "mouth stratum?")
    for name, (owner, aus) in sources.items():
        sf_loo = vote(owner)
        for stratum, mask in [("open", mouth == 1), ("closed", mouth == 0)]:
            rho, p = stats.spearmanr(aus["au_26"][mask], sf_loo[mask])
            results[f"{name}|au_26|within_{stratum}"] = dict(
                rho=float(rho), p=float(p), n=int(mask.sum()))
            print(f"  {name:<11} au_26 within {stratum:<7} n={int(mask.sum()):>4} "
                  f"rho={rho:+.3f}  p={p:.2e}")

    out = output_root() / "results" / "au_loo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"n_samples": len(paths), "classes": classes, "results": results}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
