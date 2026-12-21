"""Stages a + b on the frozen backbone: head recalibration and categorical-routed V/A.

a) EXPRESSION head retrain on frozen features, pooled AffectNet-TRAIN (adults) + child,
   with a DOMAIN-RATIO SWEEP (child up-weighting). Eval held-out adults (AffectNet-val)
   AND held-out children (subject-disjoint). Report the adult-vs-child frontier.

b) Categorical-routed V/A: per the channel diagnostic (scripts/diag_va_channel.py), the
   expression POSTERIOR (probs) reconstructs V/A better than features in-domain AND
   transfers better cross-domain. Train probs->V/A (and a features->V/A baseline) on
   AffectNet-train, evaluate on ABAW (adult cross-domain) + EmoReact (child) vs the native
   head (ABAW mean-CCC 0.335 / EmoReact valence 0.230 for EmotiEffLib).

Adult training uses a class-balanced sample of AffectNet's 414k manual-train (training.csv);
features are cached to outputs/feats/<model>_<dataset>.npz. Run: python scripts/improve_ab.py
"""
import argparse
import csv
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import torch

from childaffect.eval.runner import _load_rgb, _detection_for, Sample
from childaffect.models import load_model
from childaffect.paths import dataset_path

torch.backends.cudnn.enabled = False
CHILD = ["cafe", "childefes", "nimh_chefs", "rafd"]
# frozen features cached under feats_dir() (shared across runs)
from childaffect.paths import feats_dir
FEATS = feats_dir()
SEED = 0


def affectnet_train_samples(n_per_class=None):
    n_per_class = n_per_class or int(os.environ.get("CHILDAFFECT_AN_NPERCLASS", 6000))
    """Class-balanced sample of AffectNet manual-train (training.csv): bbox-cropped, V/A."""
    root = dataset_path("affectnet")
    rows_by_cls = {c: [] for c in range(8)}
    with open(root / "Manually_Annotated_file_lists" / "training.csv") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 9:
                continue
            try:
                expr = int(row[6])
            except ValueError:
                continue
            if expr not in rows_by_cls:
                continue
            if len(rows_by_cls[expr]) >= n_per_class * 3:   # gather pool, sample later
                continue
            rows_by_cls[expr].append(row)
    rng = np.random.default_rng(SEED)
    out = []
    for c, rows in rows_by_cls.items():
        idx = rng.permutation(len(rows))[:n_per_class]
        for i in idx:
            row = rows[i]
            x, y, w, h = (int(row[1]), int(row[2]), int(row[3]), int(row[4]))
            out.append(Sample(
                path=(root / "Manually_Annotated_Images" / row[0]).as_posix(),
                label=c, raw_label=str(c), valence=float(row[7]),
                meta={"bbox_fan": [x, y, x + w, y + h], "arousal_true": float(row[8])},
                subject=None))
    rng.shuffle(out)
    return out


def _samples(dataset):
    if dataset == "affectnet_train":
        return affectnet_train_samples()
    if dataset == "affectnet":   # val, for adult eval
        from childaffect.datasets import make_config
        from childaffect.datasets.affectnet import AffectNet
        ds = AffectNet(make_config("affectnet", extra={"subset": "val", "cleaned": False}))
        out = []
        for k in ds.records:
            s = ds._parse(k); m = dict(s["meta"]); m.pop("landmarks_fan", None)
            bb = m.get("bbox_fan")
            if bb is not None and hasattr(bb, "tolist"):
                m["bbox_fan"] = bb.tolist()
            m["arousal_true"] = s.get("arousal")
            out.append(Sample(s["path"], s["label"], s["raw_label"], m, s.get("valence")))
        return out
    from eval_model import load_samples
    return load_samples(dataset)


def extract(model, dataset, device):
    FEATS.mkdir(parents=True, exist_ok=True)
    cache = FEATS / f"{model.name}_{dataset}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    from PIL import Image
    samples = [s for s in _samples(dataset)
               if not (s.label is None and dataset in ("affectnet_train",) + tuple(CHILD))]

    if getattr(model, "self_detect", False) and hasattr(model, "features_paths"):
        # self-detecting models (LibreFace): features straight from paths
        Xlist, meta = [], []
        B = 64
        for i in range(0, len(samples), B):
            chunk = samples[i:i + B]
            embs = model.features_paths([s.path for s in chunk])
            for s, e in zip(chunk, embs):
                if e is None:
                    continue
                Xlist.append(e)
                meta.append((s.label if s.label is not None else -1,
                             s.valence if s.valence is not None else np.nan,
                             (s.meta or {}).get("arousal_true", np.nan), str(s.subject)))
            if (i + B) % 5000 < B:
                print(f"  {dataset}: {len(meta)}")
        X = np.stack(Xlist) if Xlist else np.empty((0, 0))
    else:
        items, meta = [], []
        for s in samples:
            img = _load_rgb(s.path)
            det = _detection_for(model, s.path, dataset, img, None, s.meta)
            if det is None:
                continue
            try:
                items.append(model.preprocess(Image.fromarray(img), det))
            except Exception:
                continue
            meta.append((s.label if s.label is not None else -1,
                         s.valence if s.valence is not None else np.nan,
                         (s.meta or {}).get("arousal_true", np.nan), str(s.subject)))
            if len(meta) % 5000 == 0:
                print(f"  {dataset}: {len(meta)}")
        B = 128
        X = np.concatenate([model.features(items[i:i+B]) for i in range(0, len(items), B)]) \
            if items else np.empty((0, 0))
    meta = np.array(meta, dtype=object)
    out = {"X": X, "label": meta[:, 0].astype(int), "valence": meta[:, 1].astype(float),
           "arousal": meta[:, 2].astype(float), "subject": meta[:, 3].astype(str)}
    np.savez(cache, **out); print(f"cached {cache.name}: X{X.shape}")
    return out


def ccc(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    m = np.isfinite(t) & np.isfinite(p); t, p = t[m], p[m]
    if len(t) < 2:
        return float("nan")
    return float(2 * np.cov(t, p)[0, 1] / (t.var() + p.var() + (t.mean() - p.mean())**2 + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage", default="ab", choices=["a", "ab"],
                    help="a = expression-head sweep only (skip ABAW/EmoReact V/A extraction)")
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, balanced_accuracy_score

    model = load_model(args.model, device=args.device)
    print(f"== improve {args.stage} (proper) | model={args.model} ==")
    need = ["affectnet_train", "affectnet"] + CHILD + (["abaw", "emoreact"] if args.stage == "ab" else [])
    feats = {d: extract(model, d, args.device) for d in need}

    AT, AV = feats["affectnet_train"], feats["affectnet"]   # adult train / adult held-out
    sc = StandardScaler().fit(AT["X"])
    def S(d): return sc.transform(d["X"])
    # child subject-disjoint splits
    child_tr, child_te = {}, {}
    for d in CHILD:
        C = feats[d]; uniq = sorted(set(C["subject"]))
        nt = max(1, int(len(uniq) * 0.3)); test = set(uniq[-nt:])
        te = np.array([s in test for s in C["subject"]])
        child_tr[d] = (C["X"][~te], C["label"][~te]); child_te[d] = (C["X"][te], C["label"][te])
    Xc = np.concatenate([child_tr[d][0] for d in CHILD]); yc = np.concatenate([child_tr[d][1] for d in CHILD])

    # ---- a) domain-ratio sweep ----
    print("\n## a) expression head: adult+child, child up-weight sweep")
    print(f"{'child_w':>8s} {'adultVal':>9s} " + " ".join(f"{d[:5]:>6s}" for d in CHILD))
    for w in [0.0, 1.0, 3.0, 10.0]:
        Xtr = np.concatenate([S(AT)] + ([sc.transform(Xc)] if w > 0 else []))
        ytr = np.concatenate([AT["label"]] + ([yc] if w > 0 else []))
        sw = np.concatenate([np.ones(len(AT["label"]))] + ([np.full(len(yc), w)] if w > 0 else []))
        head = LogisticRegression(max_iter=2000, class_weight="balanced")
        head.fit(Xtr, ytr, sample_weight=sw)
        adv = accuracy_score(AV["label"][AV["label"] >= 0],
                             head.predict(S(AV))[AV["label"] >= 0])
        accs = [accuracy_score(child_te[d][1], head.predict(sc.transform(child_te[d][0]))) for d in CHILD]
        print(f"{w:8.1f} {adv:9.3f} " + " ".join(f"{a:6.3f}" for a in accs))
    print(f"  (zero-shot bar: adult AN8 ~0.675; child cafe .637 nimh .690 cefs .703 rafd .950)")

    if args.stage == "a":
        return
    # ---- b) V/A: probs->V/A (diagnostic winner) + features baseline, vs native ----
    print("\n## b) V/A maps trained on AffectNet-train, vs native head")
    head8 = LogisticRegression(max_iter=2000).fit(S(AT), AT["label"])  # clean expr head
    def probs(d): return head8.predict_proba(S(d))
    reps = {"features": S, "probs": probs}
    print(f"{'rep':9s} {'target':8s} {'ABAW':>8s} {'EmoReact':>8s}")
    for rname, rep in reps.items():
        for tkey in ["valence", "arousal"]:
            y = AT[tkey]; m = np.isfinite(y)
            reg = Ridge(alpha=10.0).fit(rep(AT)[m], y[m])
            ab = ccc(feats["abaw"][tkey], reg.predict(rep(feats["abaw"])))
            em = ccc(feats["emoreact"][tkey], reg.predict(rep(feats["emoreact"])))
            print(f"{rname:9s} {tkey:8s} {ab:8.3f} {em:8.3f}")
    print("  (native head: ABAW val .375/aro .295; EmoReact val .230)")


if __name__ == "__main__":
    main()
