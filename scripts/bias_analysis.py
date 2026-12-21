"""Demographic bias deep-dive across all models on the child IMAGE datasets.

Reads the per-sample prediction JSONLs (outputs/predictions/<model>_<dataset>.jsonl),
which carry each sample's demographic meta, and asks:

  Which child-face attributes systematically degrade FER accuracy, and is the
  degradation CORROBORATED across models (real domain bias) or a single-model quirk?

For each dataset × attribute × subgroup: per-model accuracy + Wilson 95% CI, the gap
vs the model's overall accuracy, and how many of the N models degrade on that subgroup.
For the key binary contrasts (mouth open/closed, gaze direct/averted, ethnicity) it runs
a two-proportion z-test per model and a sign test across models (corroboration).

Writes <output_root>/bias.md.  Run:  python scripts/bias_analysis.py
"""

import json
import math
import re
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from childaffect.paths import output_root  # noqa: E402
PRED = output_root() / "predictions"

_RNG = np.random.default_rng(0)


def _cafe_subj(path):
    m = re.search(r'([MF]-[A-Za-z]+-\d+)\.', path.split('/')[-1])
    return m.group(1) if m else None


def _nimh_subj(path):
    m = re.match(r'([MF]\d+)', path.split('/')[-1])  # F10FA -> F10 (gender+number)
    return m.group(1) if m else None


def _boot_paired(per_subj, n=5000):
    """per_subj: list of (acc_low_cond, acc_high_cond) per child; gap=high-low.
    Two-sided cluster-bootstrap p that the mean gap is 0."""
    gaps = np.array([hi - lo for lo, hi in per_subj])
    if len(gaps) == 0:
        return 0.0, 1.0
    obs = float(gaps.mean())
    bs = np.array([gaps[_RNG.integers(0, len(gaps), len(gaps))].mean() for _ in range(n)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return obs, max(float(p), 1 / n)


def _boot_unpaired(g1, g2, n=5000):
    """two-sided cluster-bootstrap p for difference of per-child group means (g1-g2)."""
    g1, g2 = np.array(g1), np.array(g2)
    if len(g1) == 0 or len(g2) == 0:
        return 0.0, 1.0
    obs = float(g1.mean() - g2.mean())
    d = np.array([g1[_RNG.integers(0, len(g1), len(g1))].mean()
                  - g2[_RNG.integers(0, len(g2), len(g2))].mean() for _ in range(n)])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, max(float(p), 1 / n)

MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
# attribute -> optional ordered subgroup list (None = auto, sorted)
DATASETS = {
    "cafe":       {"mouth_open": None, "race": None, "gender": None, "age": None},
    "childefes":  {"ethnicity": None, "gender": None, "age": None},
    "nimh_chefs": {"gaze": None, "gender": None},
    "rafd":       {"gender": None},
}
MIN_N = 15            # ignore subgroups smaller than this
DROP = {"none", "nan", "native hawaiian or other pacific islander"}  # tiny/undefined
# the headline binary contrasts to significance-test (low-acc subgroup first)
CONTRASTS = [("cafe", "mouth_open", "True", "False"),
             ("nimh_chefs", "gaze", "averted", "direct"),
             ("childefes", "ethnicity", "black", "white")]


def load(model, ds):
    f = PRED / f"{model}_{ds}.jsonl"
    if not f.exists():
        return None
    out = {}
    for line in f.open():
        r = json.loads(line)
        if r["no_face"] or r["true_label"] is None:
            continue
        out[r["path"]] = (int(r["true_label"] == r["pred_label"]), r["meta"])
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def two_prop_z(k1, n1, k2, n2):
    """two-sided z-test for p1 != p2; returns (gap, p_value)."""
    if n1 == 0 or n2 == 0:
        return (0.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return (p1 - p2, 1.0)
    z = (p1 - p2) / se
    pval = math.erfc(abs(z) / math.sqrt(2))   # two-sided
    return (p1 - p2, pval)


def subgroup_counts(data, attr, val):
    k = n = 0
    for correct, meta in data.values():
        if str(meta.get(attr)) == val:
            n += 1
            k += correct
    return k, n


def main():
    lines = ["# Demographic bias — multi-model deep-dive\n",
             "Per-subgroup accuracy across 5 models on the child image datasets, from the "
             "per-sample prediction JSONLs. **Corroborated** = the subgroup is below the "
             "model's overall accuracy for most/all models (systematic domain bias, not a "
             "single-model quirk). CIs are Wilson 95%.\n",
             "## Reading the tables\n",
             "All numbers below are computed from your local per-sample files; nothing in this "
             "report is a pre-written conclusion. Race/ethnicity subgroups are small (a handful "
             "of children in some CAFE groups), so race-group effects are exploratory. Race "
             "labels are not a measure of skin tone: measured skin tone (ITA) is analysed by "
             "`scripts/skin_tone_ita.py` (released aggregates: `results/skin_tone_ita.json`), "
             "and the paper reports no detectable association between ITA and accuracy. "
             "Subject-level tests and multiple-testing corrections are in "
             "`scripts/demographics_full.py`.\n"]
    loaded = {ds: {m: load(m, ds) for m in MODELS} for ds in DATASETS}

    for ds, attrs in DATASETS.items():
        models = [m for m in MODELS if loaded[ds][m]]
        overall = {m: (lambda d: (sum(c for c, _ in d.values()), len(d)))(loaded[ds][m])
                   for m in models}
        lines.append(f"\n## {ds}  (models: {', '.join(models)})")
        lines.append("overall acc: " + " · ".join(
            f"{m} {overall[m][0]/overall[m][1]:.3f}" for m in models))

        for attr in attrs:
            # collect subgroup values present
            vals = set()
            for m in models:
                for _, meta in loaded[ds][m].values():
                    vals.add(str(meta.get(attr)))
            vals = [v for v in vals if v.lower() not in DROP]
            # filter by min n (use first model's counts)
            ref = models[0]
            vals = sorted(v for v in vals if subgroup_counts(loaded[ds][ref], attr, v)[1] >= MIN_N)
            if len(vals) < 2:
                continue
            lines.append(f"\n### {attr}")
            header = "| subgroup | n | " + " | ".join(models) + " | mean | #below |"
            lines.append(header)
            lines.append("|" + "---|" * (len(models) + 4))
            for v in vals:
                cells, accs, below = [], [], 0
                n_ref = subgroup_counts(loaded[ds][ref], attr, v)[1]
                for m in models:
                    k, n = subgroup_counts(loaded[ds][m], attr, v)
                    acc = k / n if n else 0
                    accs.append(acc)
                    o = overall[m][0] / overall[m][1]
                    if acc < o:
                        below += 1
                    cells.append(f"{acc:.3f}")
                mean = sum(accs) / len(accs)
                flag = " ⚠️" if below >= max(1, len(models) - 1) else ""
                lines.append(f"| {v} | {n_ref} | " + " | ".join(cells) +
                             f" | {mean:.3f} | {below}/{len(models)}{flag} |")

    # significance on headline contrasts
    lines.append("\n## Significance of key contrasts (two-proportion z-test per model + sign test)\n")
    lines.append("| contrast | model | acc(low) | acc(high) | gap | p |")
    lines.append("|---|---|---|---|---|---|")
    for ds, attr, lo, hi in CONTRASTS:
        signs = []
        for m in [m for m in MODELS if loaded[ds][m]]:
            d = loaded[ds][m]
            k1, n1 = subgroup_counts(d, attr, lo)
            k2, n2 = subgroup_counts(d, attr, hi)
            gap, p = two_prop_z(k1, n1, k2, n2)
            signs.append(gap < 0)
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            lines.append(f"| {ds}:{attr} {lo}<{hi} | {m} | {k1/n1:.3f} | {k2/n2:.3f} | "
                         f"{gap:+.3f} | {p:.3f}{star} |")
        n_neg = sum(signs)
        # sign test: all-same-direction binomial p (two-sided)
        from math import comb
        n = len(signs)
        p_sign = sum(comb(n, i) for i in range(n + 1) if i >= max(n_neg, n - n_neg)) / 2**n * 2
        lines.append(f"| **{ds}:{attr}** | sign test | | | {n_neg}/{n} models lower on `{lo}` | "
                     f"p={min(p_sign,1.0):.3f} |")

    # participant-level tests (avoid pseudoreplication: cluster by child)
    lines.append("\n## Participant-level contrasts (cluster bootstrap over children)\n")
    lines.append("Repeated images per child make image-level z-tests anti-conservative; "
                 "these resample children, not images.\n")
    lines.append("| contrast | unit | n_child | effect | p |")
    lines.append("|---|---|---|---|---|")
    # CAFE mouth open vs closed, paired within child, pooled over models
    pooled = defaultdict(lambda: {True: [], False: []})
    for m in MODELS:
        for path, (corr, meta) in (loaded["cafe"].get(m) or {}).items():
            s, mo = _cafe_subj(path), meta.get("mouth_open")
            if s is not None and mo is not None:
                pooled[s][bool(mo)].append(corr)
    per = [(np.mean(v[True]), np.mean(v[False])) for v in pooled.values() if v[True] and v[False]]
    gap, p = _boot_paired(per)
    lines.append(f"| cafe mouth closed-open | child (pooled) | {len(per)} | {gap:+.3f} | {p:.4f} |")
    # NIMH gaze direct vs averted, paired within child
    pooled = defaultdict(lambda: {"averted": [], "direct": []})
    for m in MODELS:
        for path, (corr, meta) in (loaded["nimh_chefs"].get(m) or {}).items():
            s, g = _nimh_subj(path), meta.get("gaze")
            if s is not None and g in ("averted", "direct"):
                pooled[s][g].append(corr)
    per = [(np.mean(v["averted"]), np.mean(v["direct"])) for v in pooled.values()
           if v["averted"] and v["direct"]]
    gap, p = _boot_paired(per)
    lines.append(f"| nimh gaze direct-averted | child (pooled) | {len(per)} | {gap:+.3f} | {p:.4f} |")
    # CAFE race: per-child mean acc, South-Asian vs rest, Black vs White
    subj_race, subj_acc = {}, defaultdict(list)
    for m in MODELS:
        for path, (corr, meta) in (loaded["cafe"].get(m) or {}).items():
            s, r = _cafe_subj(path), meta.get("race")
            if s is not None and r:
                subj_race[s] = str(r); subj_acc[s].append(corr)
    groups = defaultdict(list)
    for s, accs in subj_acc.items():
        groups[subj_race[s]].append(float(np.mean(accs)))
    sa = next((v for k, v in groups.items() if "south" in k.lower() or "indian" in k.lower()), [])
    rest = [a for k, v in groups.items() if not ("south" in k.lower() or "indian" in k.lower()) for a in v]
    if sa:
        gap, p = _boot_unpaired(sa, rest)
        lines.append(f"| cafe South-Asian vs rest | child | {len(sa)} | {gap:+.3f} | {p:.4f} |")
    black = next((v for k, v in groups.items() if "black" in k.lower()), [])
    white = next((v for k, v in groups.items() if "white" in k.lower() or "caucas" in k.lower()), [])
    if black and white:
        gap, p = _boot_unpaired(black, white)
        lines.append(f"| cafe Black vs White | child | {len(black)}+{len(white)} | {gap:+.3f} | {p:.4f} |")

    out = output_root() / "bias.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    print("\n".join(lines[-22:]))


if __name__ == "__main__":
    main()
