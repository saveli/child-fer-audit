"""Matched adult probe control.

The probe (tab:probe) is CAFE-train / CAFE-test, participant-disjoint, compared to the
native adult-trained head. A large probe-minus-zeroshot delta could be expected for ANY
in-domain probe, with no child effect at all: the probe absorbs dataset-specific label
conventions and capture conditions. Without an adult arm the "gap is the head, not the
features" claim is not identified.

This script runs the SAME probe protocol on adults and reports both deltas side by side.

  delta_adult << delta_child  -> the delta is child-specific; head-mismatch reading survives
  delta_adult ~= delta_child  -> the delta measures "probe beats frozen head" generically,
                                 and the localization claim must be retitled.

Protocol matching (adult arm mirrors the child arm):
  - same classifier: StandardScaler + LogisticRegression(C=1, max_iter=2000, balanced)
  - same n_train / n_test PER CLASS as the child split (so capacity and class prior match)
  - same class inventory (CAFE has no contempt; adult arm is restricted to CAFE's classes)

Caveat, stated in the paper: AffectNet ships NO identity labels
(src/childaffect/datasets/affectnet.py:64), so an identity-disjoint adult split cannot be
built. The adult arm uses a random split, which can leak identity across train/test and
therefore OVER-states delta_adult. That bias is conservative for us: if delta_child still
exceeds delta_adult under an adult-favouring split, the child effect is real.

Also reports a cross-domain probe (fit on adults, test on held-out children). A probe that
transfers adult->child would show the features carry a domain-general expression code; one
that does not isolates how much of the child probe gain is dataset-specific fitting.

CPU-only: reads cached frozen features from childaffect.paths.feats_dir().
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 (BLAS segfaults multithreaded here).

  PYTHONPATH=src python scripts/adult_probe.py --model emotiefflib
  PYTHONPATH=src python scripts/adult_probe.py --all
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from childaffect.paths import feats_dir  # noqa: E402

FEATS = feats_dir()
MODELS = ["emotiefflib", "emonet8", "openface3", "ddamfn", "libreface"]
TEST_FRAC = 0.3


def load_feats(model, tag):
    d = np.load(FEATS / f"{model}_{tag}.npz", allow_pickle=True)
    return d["X"], d["label"], d["subject"]


def fit_probe(Xtr, ytr, Xte, yte):
    """The paper's probe recipe, unchanged."""
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    pred = clf.predict(sc.transform(Xte))
    return accuracy_score(yte, pred), balanced_accuracy_score(yte, pred), (sc, clf)


def child_zeroshot(model, dataset, test_subjects):
    """Native-head accuracy on exactly the held-out children, from saved predictions."""
    from eval_model import load_samples

    sub_of = {s.path: s.subject for s in load_samples(dataset) if s.label is not None}
    hit, n = 0, 0
    pf = output_root() / "predictions" / f"{model}_{dataset}.jsonl"
    for line in pf.open():
        r = json.loads(line)
        if r["no_face"] or r["true_label"] is None:
            continue
        if sub_of.get(r["path"]) in test_subjects:
            n += 1
            hit += int(r["true_label"] == r["pred_label"])
    return hit / n if n else float("nan"), n


def adult_zeroshot_per_class(model):
    """Native-head AffectNet-val accuracy PER TRUE CLASS, from saved predictions.

    Row-level alignment between the prediction files and the feature cache is not reliable:
    the two runs can disagree on which faces the detector found (LibreFace, whose MediaPipe
    self-alignment is the shakiest, has 3973 scored rows against 3977 cached features), and
    the cache stores no paths to join on.

    Per-class accuracy sidesteps this entirely. The adult arm samples a fixed number of test
    images PER CLASS, so the class-weighted mean of these per-class accuracies is an unbiased
    estimate of the native head's accuracy on a sample with that exact class composition,
    which is the quantity the probe is compared against. It gives up per-sample pairing (a
    little extra variance, averaged out over seeds) and needs no alignment.

    Undetected faces are excluded, matching the paper's protocol: LibreFace's AffectNet
    number is recognition-conditional.
    """
    pf = output_root() / "predictions" / f"anval_{model}_raw.jsonl"
    hit, tot = {}, {}
    for line in pf.open():
        r = json.loads(line)
        if r["true_label"] is None or r["no_face"]:
            continue
        c = int(r["true_label"])
        tot[c] = tot.get(c, 0) + 1
        hit[c] = hit.get(c, 0) + int(r["true_label"] == r["pred_label"])
    return {c: hit[c] / tot[c] for c in tot}, tot


def per_class_counts(y):
    c, n = np.unique(y, return_counts=True)
    return dict(zip(c.tolist(), n.tolist()))


def sample_matched(y, want, rng):
    """Draw indices matching `want` (class -> count). Returns idx, and any shortfall."""
    idx, short = [], {}
    for cls, k in want.items():
        pool = np.flatnonzero(y == cls)
        if len(pool) == 0:
            short[cls] = k
            continue
        take = min(k, len(pool))
        if take < k:
            short[cls] = k - take
        idx.append(rng.choice(pool, size=take, replace=False))
    return (np.concatenate(idx) if idx else np.array([], dtype=int)), short


def run_model(model, dataset="cafe", n_seeds=10, verbose=True):
    Xc, yc, sc_ = load_feats(model, dataset)
    Xa_tr, ya_tr, _ = load_feats(model, "affectnet_train")
    Xa_te, ya_te, _ = load_feats(model, "affectnet")

    zs_by_class, zs_n = adult_zeroshot_per_class(model)

    child_classes = sorted(set(yc.tolist()))
    missing = [c for c in child_classes if c not in zs_by_class]
    if missing:
        raise SystemExit(f"{model}: no AffectNet-val predictions for classes {missing}")
    Xa_tr, ya_tr = Xa_tr[np.isin(ya_tr, child_classes)], ya_tr[np.isin(ya_tr, child_classes)]
    keep_te = np.isin(ya_te, child_classes)
    Xa_te, ya_te = Xa_te[keep_te], ya_te[keep_te]

    uniq = sorted(set(sc_.tolist()))
    n_test = max(1, int(len(uniq) * TEST_FRAC))
    rows = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        # --- child arm: participant-disjoint. seed 0 = the paper's deterministic split.
        if seed == 0:
            test_subj = set(uniq[-n_test:])
        else:
            test_subj = set(rng.choice(uniq, size=n_test, replace=False).tolist())
        te = np.array([s in test_subj for s in sc_])
        tr = ~te
        c_acc, c_bal, (fit_sc, fit_clf) = fit_probe(Xc[tr], yc[tr], Xc[te], yc[te])
        c_zs, c_n = child_zeroshot(model, dataset, test_subj)

        # --- adult arm: same per-class train/test sizes, random split (no identities).
        want_tr, want_te = per_class_counts(yc[tr]), per_class_counts(yc[te])
        i_tr, short_tr = sample_matched(ya_tr, want_tr, rng)
        i_te, short_te = sample_matched(ya_te, want_te, rng)
        a_acc, a_bal, _ = fit_probe(Xa_tr[i_tr], ya_tr[i_tr], Xa_te[i_te], ya_te[i_te])
        # class-weighted native-head accuracy over the SAME class composition as the sample
        cls_te, cnt_te = np.unique(ya_te[i_te], return_counts=True)
        a_zs = float(np.sum([zs_by_class[int(c)] * n for c, n in zip(cls_te, cnt_te)])
                     / cnt_te.sum())

        # --- cross-domain: child-fitted probe applied to matched adults, and vice versa.
        x_adult = accuracy_score(ya_te[i_te], fit_clf.predict(fit_sc.transform(Xa_te[i_te])))
        sc2 = StandardScaler().fit(Xa_tr[i_tr])
        clf2 = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf2.fit(sc2.transform(Xa_tr[i_tr]), ya_tr[i_tr])
        x_child = accuracy_score(yc[te], clf2.predict(sc2.transform(Xc[te])))

        rows.append(dict(
            seed=seed,
            child_probe=c_acc, child_probe_bal=c_bal, child_zeroshot=c_zs,
            child_delta=c_acc - c_zs, child_n_test=int(te.sum()), child_n_zs=c_n,
            adult_probe=a_acc, adult_probe_bal=a_bal, adult_zeroshot=a_zs,
            adult_delta=a_acc - a_zs, adult_n_train=int(len(i_tr)), adult_n_test=int(len(i_te)),
            cross_child_head_on_adults=x_adult, cross_adult_head_on_children=x_child,
            shortfall_train=short_tr, shortfall_test=short_te,
        ))
        if verbose:
            print(f"  seed {seed}: child {c_zs:.3f}->{c_acc:.3f} (D{c_acc-c_zs:+.3f}) | "
                  f"adult {a_zs:.3f}->{a_acc:.3f} (D{a_acc-a_zs:+.3f})")

    def agg(k):
        v = np.array([r[k] for r in rows], dtype=float)
        return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))

    summary = {k: agg(k) for k in
               ["child_probe", "child_zeroshot", "child_delta",
                "adult_probe", "adult_zeroshot", "adult_delta",
                "cross_child_head_on_adults", "cross_adult_head_on_children"]}
    summary["delta_gap"] = {
        "mean": summary["child_delta"]["mean"] - summary["adult_delta"]["mean"]}
    return dict(model=model, dataset=dataset, n_seeds=n_seeds,
                classes=child_classes, rows=rows, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--dataset", default="cafe")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    out_dir = output_root() / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = MODELS if args.all else [args.model]
    allres = {}

    for m in models:
        print(f"\n=== {m} on {args.dataset} ===")
        res = run_model(m, args.dataset, args.seeds)
        allres[m] = res
        s = res["summary"]
        print(f"  CHILD delta {s['child_delta']['mean']:+.3f} +- {s['child_delta']['std']:.3f}")
        print(f"  ADULT delta {s['adult_delta']['mean']:+.3f} +- {s['adult_delta']['std']:.3f}")
        print(f"  gap (child-adult) {s['delta_gap']['mean']:+.3f}")
        (out_dir / f"adult_probe_{m}_{args.dataset}.json").write_text(json.dumps(res, indent=1))

    if len(models) > 1:
        print(f"\n{'model':<13}{'child ZS':>9}{'child pr':>9}{'D_child':>9}"
              f"{'adult ZS':>9}{'adult pr':>9}{'D_adult':>9}{'gap':>8}")
        for m, r in allres.items():
            s = r["summary"]
            print(f"{m:<13}{s['child_zeroshot']['mean']:>9.3f}{s['child_probe']['mean']:>9.3f}"
                  f"{s['child_delta']['mean']:>+9.3f}{s['adult_zeroshot']['mean']:>9.3f}"
                  f"{s['adult_probe']['mean']:>9.3f}{s['adult_delta']['mean']:>+9.3f}"
                  f"{s['delta_gap']['mean']:>+8.3f}")
        (out_dir / f"adult_probe_ALL_{args.dataset}.json").write_text(
            json.dumps({m: r["summary"] for m, r in allres.items()}, indent=1))


if __name__ == "__main__":
    main()
