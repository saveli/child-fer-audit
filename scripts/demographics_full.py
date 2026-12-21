"""Complete demographic subgroup reporting.

Table 5 (tab:bias) in full: subject counts, effect sizes, CIs and a multiple-testing
policy for every slice. The South-Asian result rests on 10 children and is exploratory.

This emits the full table: for every subgroup of every slice, the number of CHILDREN and
images, per-model accuracy, the pooled effect against its control, a participant-level
cluster-bootstrap CI, and a p-value, plus Holm and Benjamini-Hochberg corrections applied
across the whole family of contrasts actually tested.

Multiplicity note: the correction family is every subgroup-vs-control contrast we report,
across all slices (mouth, race, gender, age, gaze). Correcting within a slice only would
understate the search. This is the honest denominator: a result surviving Holm here is a
result that survives the search we actually ran.

CPU-only, reads outputs/predictions/*.jsonl only.
  PYTHONPATH=src:scripts python scripts/demographics_full.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np

MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
N_BOOT = 5000
# A cluster bootstrap over n children has no variance at n=1 and almost none at n=2, so such
# subgroups return p~0 as an artifact of the resampling, not evidence. They are reported
# descriptively but kept OUT of the multiplicity family, where they would otherwise both
# fake significance for themselves and inflate the family size against the real contrasts.
MIN_CHILDREN = 5
LOCAL_NOTE = ("this local rerun contains unsuppressed small cells: keep it local, do not "
              "share or publish it (README section 4.3 lists the release suppression)")
# slice -> (dataset, meta key, control subgroup). Control is the reference level the paper
# contrasts against; None means "all other subgroups pooled".
SLICES = [
    ("mouth", "cafe", "mouth_open", False),
    ("race", "cafe", "race", "White"),
    ("gender", "cafe", "gender", "M"),
    ("age", "cafe", "age", None),
    ("gaze", "nimh_chefs", "gaze", None),
]


def load(ds, sub_of):
    out = {}
    for m in MODELS:
        for line in (output_root() / "predictions" / f"{m}_{ds}.jsonl").open():
            r = json.loads(line)
            if r["no_face"] or r["true_label"] is None:
                continue
            key = (sub_of.get(r["path"], r["path"]), r["path"])
            e = out.setdefault(key, dict(meta=r["meta"] or {}, ok={}))
            e["ok"][m] = int(r["true_label"] == r["pred_label"])
    return out


def per_child(rows, model=None):
    """subject -> mean accuracy (pooled over models, or one model)."""
    agg = {}
    for (sub, _), e in rows.items():
        if model:
            if model not in e["ok"]:
                continue
            v = e["ok"][model]
        else:
            if len(e["ok"]) < len(MODELS):
                continue
            v = float(np.mean([e["ok"][m] for m in MODELS]))
        agg.setdefault(sub, []).append(v)
    return {s: float(np.mean(v)) for s, v in agg.items()}


def boot_diff(a, b, n=N_BOOT, seed=0):
    """Cluster bootstrap over children: mean(a) - mean(b), CI and two-sided p."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    d = a.mean() - b.mean()
    draws = np.array([rng.choice(a, len(a), True).mean() - rng.choice(b, len(b), True).mean()
                      for _ in range(n)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # two-sided bootstrap p: how often does the recentred distribution exceed |d|
    p = float(2 * min((draws - d >= abs(d)).mean(), (draws - d <= -abs(d)).mean()))
    return float(d), float(lo), float(hi), min(1.0, p)


def holm(ps):
    idx = np.argsort(ps)
    m, out, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * ps[i])
        out[i] = min(1.0, run)
    return out


def bh(ps):
    idx = np.argsort(ps)
    m, out, prev = len(ps), [0.0] * len(ps), 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]
        prev = min(prev, m / (rank + 1) * ps[i])
        out[i] = min(1.0, prev)
    return out


def main():
    from eval_model import load_samples

    contrasts, report = [], {}
    for name, ds, key, control in SLICES:
        sub_of = {s.path: s.subject for s in load_samples(ds) if s.label is not None}
        rows = load(ds, sub_of)
        vals = {}
        for k, e in rows.items():
            v = e["meta"].get(key)
            vals.setdefault(str(v), {})[k] = e
        if len(vals) < 2:
            print(f"[skip] slice {name}: only levels {list(vals)}")
            continue

        print(f"\n=== {name}  ({ds}, meta['{key}']) ===")
        print(f"{'subgroup':<30}{'#kids':>6}{'#img':>6}{'acc':>7}"
              + "".join(f"{m[:8]:>9}" for m in MODELS) + f"{'vs ctrl':>9}{'95% CI':>18}{'p':>9}")
        rep = report.setdefault(name, {"dataset": ds, "key": key, "subgroups": {}})
        pc_all = {lvl: per_child(sub) for lvl, sub in vals.items()}
        ctrl_key = str(control) if control is not None else None

        for lvl in sorted(vals, key=lambda L: -len(pc_all[L])):
            sub = vals[lvl]
            pc = pc_all[lvl]
            n_kids, n_img = len(pc), len(sub)
            acc = float(np.mean(list(pc.values()))) if pc else float("nan")
            per_m = {m: float(np.mean(list(per_child(sub, m).values()) or [np.nan]))
                     for m in MODELS}
            if ctrl_key is not None and lvl != ctrl_key and ctrl_key in pc_all:
                ref = list(pc_all[ctrl_key].values())
            elif ctrl_key is None:
                ref = [v for L2, d in pc_all.items() if L2 != lvl for v in d.values()]
            else:
                ref = None
            if ref:
                d, lo, hi, p = boot_diff(list(pc.values()), ref)
                # For a 2-level slice with no named control, "A vs rest" and "B vs rest" are
                # the same contrast with the sign flipped; count it once.
                dup = (ctrl_key is None and len(vals) == 2
                       and any(c["slice"] == name for c in contrasts))
                eligible = n_kids >= MIN_CHILDREN and not dup
                contrasts.append(dict(slice=name, subgroup=lvl, d=d, lo=lo, hi=hi, p=p,
                                      n_kids=n_kids, n_img=n_img, in_family=eligible,
                                      excluded=None if eligible else
                                      ("duplicate of complementary contrast" if dup
                                       else f"n_children<{MIN_CHILDREN}")))
                flag = "" if eligible else "  (excl)"
                tail = f"{d:>+9.3f}{f'[{lo:+.3f},{hi:+.3f}]':>18}{p:>9.3f}{flag}"
            else:
                d = lo = hi = p = float("nan")
                tail = f"{'(control)':>9}{'':>18}{'':>9}"
            print(f"{lvl[:29]:<30}{n_kids:>6}{n_img:>6}{acc:>7.3f}"
                  + "".join(f"{per_m[m]:>9.3f}" for m in MODELS) + tail)
            rep["subgroups"][lvl] = dict(n_children=n_kids, n_images=n_img, acc=acc,
                                         per_model=per_m, diff=d, lo=lo, hi=hi, p=p)

    fam = [c for c in contrasts if c["in_family"]]
    ps = [c["p"] for c in fam]
    h, b = holm(ps), bh(ps)
    for c, hv, bv in zip(fam, h, b):
        c["p_holm"], c["p_bh"] = hv, bv

    print(f"\n=== multiplicity correction over the {len(fam)} eligible contrasts "
          f"({len(contrasts)-len(fam)} excluded: n_children<{MIN_CHILDREN} or duplicate) ===")
    print(f"{'slice':<9}{'subgroup':<30}{'#kids':>6}{'diff':>9}{'p':>9}{'p_holm':>9}{'p_BH':>9}"
          f"{'survives':>10}")
    for c in sorted(fam, key=lambda c: c["p"]):
        surv = "Holm" if c["p_holm"] < 0.05 else ("BH" if c["p_bh"] < 0.05 else "-")
        print(f"{c['slice']:<9}{c['subgroup'][:29]:<30}{c['n_kids']:>6}{c['d']:>+9.3f}"
              f"{c['p']:>9.3f}{c['p_holm']:>9.3f}{c['p_bh']:>9.3f}{surv:>10}")
    excl = [c for c in contrasts if not c["in_family"]]
    if excl:
        print(f"\nexcluded from the family (descriptive only): " + ", ".join(
            f"{c['slice']}/{c['subgroup'][:20]} (n={c['n_kids']}, {c['excluded']})"
            for c in excl))

    # local rerun: exact counts of every cell, never the released (suppressed) file
    out = output_root() / "results" / "demographics_full_local.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(slices=report, contrasts=contrasts,
                                   n_contrasts=len(contrasts), n_boot=N_BOOT), indent=1))
    print(f"\nwrote {out}\n  " + LOCAL_NOTE)


if __name__ == "__main__":
    main()
