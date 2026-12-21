"""Stage-a robustness: (1) multi-seed error bars, (2) cross-DATASET transfer.

The stage-a table (improve_ab.py) is a single deterministic run (child test split = last 30%
of subjects). Two robustness checks, both on the cached frozen features (no GPU):

(1) --mode seeds: re-randomise the participant-disjoint child split over N seeds, refit the head,
    report mean+/-std per (child up-weight w, dataset). Answers "is +0.2 just noise on n=80/158?".

(2) --mode crossdata: hold out a WHOLE child dataset, train the head on AffectNet + the OTHER
    three child sets, test on the held-out set's every sample. Rotate. Answers the deployment
    question the within-dataset split cannot: does the head fix transfer to a NEW child collection,
    not just new children of a seen one? Compare adult-only (w=0) vs pooled-child (w=10) on the
    held set.

Reads the cached frozen features of all 5 models (`feats_dir()`). Run:
    PYTHONPATH=src python scripts/stage_a_robust.py --mode both --seeds 10
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from childaffect.paths import feats_dir

CHILD = ["cafe", "childefes", "nimh_chefs", "rafd"]
MODELS = ["emotiefflib", "emonet8", "ddamfn", "openface3", "libreface"]
FEATS = feats_dir()


def load(model, ds):
    d = np.load(FEATS / f"{model}_{ds}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


# Adult anchor size for the seed study. The data-efficiency figure uses an 8k anchor
# (sec/7_method), so the default here is 8000. NOTE: tab:fix itself was produced by
# improve_ab.py on the FULL AffectNet-train sample (<=6000/class, 43.5k), not 8k, so the seed
# study's point estimates sit below tab:fix; its deliverable is the split-to-split std, which is
# dominated by child test-set size. Override with --n_adult (e.g. 43553) to match tab:fix.
N_ADULT = 8000


def fit_head(Xtr, ytr, sw):
    # 2000 matches improve_ab.py:195, which produced the published tab:fix. At 300 lbfgs did
    # not converge, so the error bars described a different fit than the point estimates.
    h = LogisticRegression(max_iter=2000, class_weight="balanced")
    h.fit(Xtr, ytr, sample_weight=sw)
    return h


def prep(model, n_adult=None):
    N_ADULT = n_adult if n_adult is not None else globals()["N_ADULT"]
    AT, AV = load(model, "affectnet_train"), load(model, "affectnet")
    if N_ADULT and len(AT["label"]) > N_ADULT:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(AT["label"]), N_ADULT, replace=False)
        AT = {k: v[idx] for k, v in AT.items()}
    sc = StandardScaler().fit(AT["X"])
    child = {d: load(model, d) for d in CHILD}
    return AT, AV, sc, child


def split_child(C, rng, frac=0.3):
    uniq = sorted(set(C["subject"].tolist()))
    rng.shuffle(uniq)
    nt = max(1, int(len(uniq) * frac))
    test = set(uniq[:nt])
    te = np.array([s in test for s in C["subject"]])
    return ~te, te


def run_seeds(model, n_seeds, ws=(0.0, 10.0), n_adult=None):
    AT, AV, sc, child = prep(model, n_adult)
    Xat, yat = sc.transform(AT["X"]), AT["label"]
    av_m = AV["label"] >= 0
    Xav, yav = sc.transform(AV["X"])[av_m], AV["label"][av_m]
    Xc_all = {d: sc.transform(child[d]["X"]) for d in CHILD}   # standardise once
    # the w=0 (adult-only) head is seed-independent -> fit ONCE; only its eval split varies.
    heads = {0.0: fit_head(Xat, yat, np.ones(len(yat)))}
    acc = {w: {"adult": [], **{d: [] for d in CHILD}} for w in ws}
    for seed in range(n_seeds):
        rng = np.random.RandomState(seed)
        tr_idx, te_idx = {}, {}
        for d in CHILD:
            tr_idx[d], te_idx[d] = split_child(child[d], rng)
        # refit only the seed-dependent w>0 heads
        for w in ws:
            if w > 0:
                Xc = np.concatenate([Xc_all[d][tr_idx[d]] for d in CHILD])
                yc = np.concatenate([child[d]["label"][tr_idx[d]] for d in CHILD])
                Xtr = np.concatenate([Xat, Xc]); ytr = np.concatenate([yat, yc])
                sw = np.concatenate([np.ones(len(yat)), np.full(len(yc), w)])
                heads[w] = fit_head(Xtr, ytr, sw)
        for w in ws:
            h = heads[w]
            acc[w]["adult"].append(accuracy_score(yav, h.predict(Xav)))
            for d in CHILD:
                acc[w][d].append(accuracy_score(child[d]["label"][te_idx[d]],
                                                h.predict(Xc_all[d][te_idx[d]])))
    return acc


def run_crossdata(model, ws=(0.0, 10.0)):
    AT, AV, sc, child = prep(model)
    Xat, yat = sc.transform(AT["X"]), AT["label"]
    out = {}
    for held in CHILD:
        others = [d for d in CHILD if d != held]
        Xc = np.concatenate([sc.transform(child[d]["X"]) for d in others])
        yc = np.concatenate([child[d]["label"] for d in others])
        Xte = sc.transform(child[held]["X"]); yte = child[held]["label"]
        out[held] = {}
        for w in ws:
            if w > 0:
                Xtr = np.concatenate([Xat, Xc]); ytr = np.concatenate([yat, yc])
                sw = np.concatenate([np.ones(len(yat)), np.full(len(yc), w)])
            else:
                Xtr, ytr, sw = Xat, yat, np.ones(len(yat))
            h = fit_head(Xtr, ytr, sw)
            out[held][w] = accuracy_score(yte, h.predict(Xte))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["seeds", "crossdata", "both"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n_adult", type=int, default=N_ADULT,
                    help="AffectNet-train anchor size; 8000 matches the paper's tab:fix")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out", default=str(output_root() / "stage_a_robust.json"))
    args = ap.parse_args()
    result = {}

    if args.mode in ("seeds", "both"):
        print(f"\n===== MULTI-SEED ({args.seeds} seeds), mean+/-std =====")
        for m in args.models:
            acc = run_seeds(m, args.seeds, n_adult=args.n_adult)
            result.setdefault(m, {})["seeds"] = {
                str(w): {k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items()}
                for w, d in acc.items()}
            for w in (10.0,):
                cells = " ".join(f"{d[:5]}={np.mean(acc[w][d]):.3f}±{np.std(acc[w][d]):.3f}"
                                 for d in ["adult"] + CHILD)
                print(f"{m:12s} w={w:>4}: {cells}")

    if args.mode in ("crossdata", "both"):
        print(f"\n===== CROSS-DATASET (train on 3 child sets, test on held-out 4th) =====")
        print(f"{'model':12s} {'held':10s} {'adult-only':>10s} {'+child(w10)':>11s} {'Δ':>7s}")
        for m in args.models:
            cd = run_crossdata(m)
            result.setdefault(m, {})["crossdata"] = {
                h: {str(w): float(a) for w, a in d.items()} for h, d in cd.items()}
            for held in CHILD:
                a0, a10 = cd[held][0.0], cd[held][10.0]
                print(f"{m:12s} {held:10s} {a0:10.3f} {a10:11.3f} {a10-a0:+7.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
