"""Error mechanism: WHY open-mouth child faces fail, across all models + AU grounding.

#1 Confusion conditioned on attribute (CAFE): among non-surprise faces, how often does
   each model predict surprise — split by mouth open/closed? And where do open-mouth
   errors actually go? Establishes the open-mouth→surprise mechanism across all 5 models.

#2 AU grounding: LibreFace gives per-sample AU intensities. We bin CAFE by AU26 (jaw
   drop) / AU25 (lips part) and show the surprise-misprediction rate rises with jaw-drop
   intensity — grounding the bias in a concrete facial action, not just the metadata flag.

Appends a "## Error mechanism" section to <output_root>/bias.md.  Run: python scripts/error_mechanism.py
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from childaffect.paths import output_root  # noqa: E402
PRED = output_root() / "predictions"
MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
SURPRISE = 3  # AffectNet-8 index
IDX = {0: "neu", 1: "hap", 2: "sad", 3: "sur", 4: "fea", 5: "dis", 6: "ang", 7: "con"}


def load(model, ds):
    out = {}
    f = PRED / f"{model}_{ds}.jsonl"
    for line in f.open():
        r = json.loads(line)
        if r["no_face"] or r["true_label"] is None:
            continue
        out[r["path"]] = r
    return out


def spearman(x, y):
    """Tie-corrected Spearman rho (scipy). The former argsort().argsort() ranks broke ties
    arbitrarily (rho 0.46 instead of the paper's 0.50)."""
    from scipy.stats import spearmanr
    return float(spearmanr(np.asarray(x, float), np.asarray(y, float))[0])


def main():
    L = ["\n## Error mechanism — why open-mouth fails (multi-model + AU grounding)\n"]
    data = {m: load(m, "cafe") for m in MODELS}

    # ---- #1 surprise over-prediction by mouth state, per model ----
    L.append("**Surprise over-prediction** — P(pred=surprise | true≠surprise) on CAFE, "
             "by mouth state. Open mouths are read as surprise:\n")
    L.append("| model | closed | open | lift |")
    L.append("|---|---|---|---|")
    for m in MODELS:
        rows = [r for r in data[m].values() if r["true_label"] != SURPRISE]
        def rate(open_):
            sub = [r for r in rows if bool(r["meta"].get("mouth_open")) == open_]
            return np.mean([r["pred_label"] == SURPRISE for r in sub]) if sub else 0.0
        c, o = rate(False), rate(True)
        L.append(f"| {m} | {c:.3f} | {o:.3f} | {o-c:+.3f} |")

    # ---- #1 where do open-mouth errors go (pooled across models) ----
    L.append("\n**Open-mouth error sink** — predicted-class distribution of MISclassified "
             "open-mouth faces (pooled over 5 models):\n")
    sink = {}
    tot = 0
    for m in MODELS:
        for r in data[m].values():
            if bool(r["meta"].get("mouth_open")) and r["pred_label"] != r["true_label"]:
                sink[r["pred_label"]] = sink.get(r["pred_label"], 0) + 1
                tot += 1
    parts = sorted(sink.items(), key=lambda kv: -kv[1])
    L.append("  " + " · ".join(f"{IDX[k]} {v/tot:.0%}" for k, v in parts))

    # ---- #2 AU grounding (LibreFace AU26 jaw-drop / AU25 lips-part) ----
    lf = data["libreface"]
    L.append("\n**AU grounding** (LibreFace AU intensities on CAFE). Per sample, "
             "`surprise_frac` = fraction of the 5 models predicting surprise. "
             "Spearman ρ vs AU intensity:\n")
    paths = [p for p in lf if all(p in data[m] for m in MODELS)]
    surprise_frac = {p: np.mean([data[m][p]["pred_label"] == SURPRISE for m in MODELS])
                     for p in paths}
    for au in ["au_26_intensity", "au_25_intensity"]:
        aui = [lf[p]["extras"]["au_intensity"].get(au, 0.0) for p in paths]
        sf = [surprise_frac[p] for p in paths]
        rho = spearman(aui, sf)
        # binned rate
        a = np.array(aui); order = np.argsort(a)
        terc = np.array_split(order, 3)
        rates = [np.mean([sf[i] for i in t]) for t in terc]
        means = [np.mean([a[i] for i in t]) for t in terc]
        L.append(f"- **{au}**: ρ={rho:+.3f} | surprise-rate by intensity tercile "
                 f"low({means[0]:.2f})→{rates[0]:.2f}, mid({means[1]:.2f})→{rates[1]:.2f}, "
                 f"high({means[2]:.2f})→{rates[2]:.2f}")

    # ---- South Asian error sink (the other corroborated subgroup) ----
    L.append("\n**South Asian error sink** (CAFE, pooled, misclassified):\n")
    sink2 = {}; tot2 = 0
    for m in MODELS:
        for r in data[m].values():
            if str(r["meta"].get("race")) == "South Asian" and r["pred_label"] != r["true_label"]:
                sink2[r["pred_label"]] = sink2.get(r["pred_label"], 0) + 1
                tot2 += 1
    parts2 = sorted(sink2.items(), key=lambda kv: -kv[1])
    L.append("  " + " · ".join(f"{IDX[k]} {v/tot2:.0%}" for k, v in parts2))

    bias = output_root() / "bias.md"
    bias.write_text(bias.read_text() + "\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nappended to {bias}")


if __name__ == "__main__":
    main()
