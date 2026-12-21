"""Stage-a extras (head recalibration, Sec 7): data efficiency and bias repair.

(1) --mode dataeff : how MUCH target data does the head recalibration need? The cross-dataset
    result (stage_a_robust) showed the fix is in-distribution; this quantifies it. Train the head
    on AffectNet + N subjects from the target dataset (varying N), test on held-out target subjects.
    Curve: child accuracy vs #target subjects. Turns the limitation into deployment guidance.

(2) --mode biasrepair : does the fix repair the AU26/open-mouth -> surprise bias (Sec 5)? Compares
    the native zero-shot head to the recalibrated head on CAFE held-out subjects: open-mouth
    accuracy and fear->surprise / surprise-over-prediction, before vs after. Ties Sec 5 to Sec 7.
    Needs mouth_open + native preds aligned to features -> re-extracts CAFE (GPU, one model).

Cached feats are reused for dataeff (CPU). Run single-threaded BLAS (multithreaded BLAS segfaulted
in the LogReg path on our machine):
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/stage_a_extras.py --mode dataeff
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from stage_a_robust import load, CHILD, MODELS
from childaffect.labels import AFFECTNET8

N_ADULT = 8000        # fixed small adult anchor; the question is how much CHILD data is needed
SURPRISE = AFFECTNET8["surprise"]
FEAR = AFFECTNET8["fear"]


def fit_head(Xtr, ytr, sw):
    h = LogisticRegression(max_iter=300, class_weight="balanced")
    h.fit(Xtr, ytr, sample_weight=sw)
    return h


def prep_adult(model):
    AT = load(model, "affectnet_train")
    rng = np.random.RandomState(0)
    idx = rng.choice(len(AT["label"]), min(N_ADULT, len(AT["label"])), replace=False)
    AT = {k: v[idx] for k, v in AT.items()}
    sc = StandardScaler().fit(AT["X"])
    return sc.transform(AT["X"]), AT["label"], sc


def data_efficiency(model, dataset, Ns, seeds=4):
    Xat, yat, sc = prep_adult(model)
    C = load(model, dataset)
    Xc = sc.transform(C["X"]); yc = C["label"]; subj = C["subject"]
    uniq = sorted(set(subj.tolist()))
    # fixed held-out test = last 30% subjects (deterministic, matches the table convention)
    nt = max(1, int(len(uniq) * 0.3)); test = set(uniq[-nt:])
    te = np.array([s in test for s in subj])
    train_subj = [s for s in uniq if s not in test]
    out = {}
    for N in Ns:
        accs = []
        for seed in range(seeds):
            rng = np.random.RandomState(seed)
            n = min(N, len(train_subj))
            picked = set(rng.choice(train_subj, n, replace=False).tolist())
            m = np.array([s in picked for s in subj]) & ~te
            if m.sum() == 0:
                continue
            Xtr = np.concatenate([Xat, Xc[m]]); ytr = np.concatenate([yat, yc[m]])
            sw = np.concatenate([np.ones(len(yat)), np.full(int(m.sum()), 10.0)])
            h = fit_head(Xtr, ytr, sw)
            accs.append(accuracy_score(yc[te], h.predict(Xc[te])))
        out[N] = (float(np.mean(accs)), float(np.std(accs))) if accs else (float("nan"), 0.0)
    # zero-data baseline (adult-only head) for the floor
    h0 = fit_head(Xat, yat, np.ones(len(yat)))
    out[0] = (float(accuracy_score(yc[te], h0.predict(Xc[te]))), 0.0)
    return out


def extract_cafe_bias(model_name, device="cuda:0"):
    """Re-extract CAFE: features + native zero-shot pred + true label + subject + mouth_open."""
    import torch
    torch.backends.cudnn.enabled = False
    from PIL import Image
    from childaffect.models import load_model
    from childaffect.eval.runner import _load_rgb, _detection_for
    from eval_model import load_samples
    model = load_model(model_name, device=device)
    samples = [s for s in load_samples("cafe") if s.label is not None]
    feats, lab, subj, mouth, items, keep = [], [], [], [], [], []
    for i, s in enumerate(samples):
        try:
            img = _load_rgb(s.path)
            det = _detection_for(model, s.path, "cafe", img, None, s.meta)
            if det is None:
                continue
            items.append(model.preprocess(Image.fromarray(img), det))
            keep.append(s)
        except Exception as e:
            print(f"  skip {i}: {type(e).__name__}", flush=True)
            continue
        if (i + 1) % 300 == 0:
            print(f"  extract {i+1}/{len(samples)}, kept {len(items)}", flush=True)
    print(f"extracted {len(items)} CAFE crops", flush=True)
    B = 128
    X = np.concatenate([model.features(items[i:i+B]) for i in range(0, len(items), B)])
    # native zero-shot predictions (argmax of the model's own logits8)
    preds = []
    for i in range(0, len(items), B):
        out = model.predict(items[i:i+B])
        preds.append(np.asarray(out["logits8"]).argmax(1))
    zs = np.concatenate(preds)
    lab = np.array([s.label for s in keep])
    subj = np.array([str(s.subject) for s in keep])
    mouth = np.array([(s.meta or {}).get("mouth_open") for s in keep], dtype=object)
    return X, lab, subj, mouth, zs


def bias_repair(model_name="emotiefflib"):
    X, y, subj, mouth, zs = extract_cafe_bias(model_name)
    # recalibrated head: AffectNet + CAFE-train subjects (subject-disjoint), eval CAFE-test
    Xat, yat, sc = prep_adult(model_name)
    Xs = sc.transform(X)
    uniq = sorted(set(subj.tolist()))
    nt = max(1, int(len(uniq) * 0.3)); test = set(uniq[-nt:])
    te = np.array([s in test for s in subj]); tr = ~te
    sw = np.concatenate([np.ones(len(yat)), np.full(int(tr.sum()), 10.0)])
    h = fit_head(np.concatenate([Xat, Xs[tr]]), np.concatenate([yat, y[tr]]), sw)
    rc = h.predict(Xs)   # recalibrated preds (all; we slice test)

    def rates(pred, mask):
        m = mask & te
        acc = accuracy_score(y[m], pred[m]) if m.sum() else float("nan")
        # surprise over-prediction on this slice
        sp = float(np.mean(pred[m] == SURPRISE)) if m.sum() else float("nan")
        return acc, sp, int(m.sum())

    openm = mouth == True
    closem = mouth == False
    fearm = y == FEAR
    print(f"\n== bias repair on CAFE held-out ({model_name}) ==")
    print(f"{'slice':16s} {'n':>4s} {'zs-acc':>7s} {'rc-acc':>7s} {'zs-surp':>8s} {'rc-surp':>8s}")
    for name, mask in [("open-mouth", openm), ("closed-mouth", closem), ("true-fear", fearm)]:
        za, zsp, n = rates(zs, mask)
        ra, rsp, _ = rates(rc, mask)
        print(f"{name:16s} {n:4d} {za:7.3f} {ra:7.3f} {zsp:8.3f} {rsp:8.3f}")
    return {"model": model_name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dataeff", choices=["dataeff", "biasrepair"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--dataset", default="cafe")
    ap.add_argument("--out", default=str(output_root() / "stage_a_extras.json"))
    args = ap.parse_args()

    if args.mode == "dataeff":
        Ns = [1, 3, 5, 10, 25, 50]
        result = {}
        print(f"== data efficiency on {args.dataset}: child acc vs #target subjects (w=10) ==")
        print(f"{'model':12s} {'N=0':>10s} " + " ".join(f"N={n:<8d}" for n in Ns))
        for m in args.models:
            o = data_efficiency(m, args.dataset, Ns)
            result[m] = {str(k): v for k, v in o.items()}
            cells = f"{o[0][0]:.3f}      " + " ".join(f"{o[n][0]:.3f}±{o[n][1]:.2f}" for n in Ns)
            print(f"{m:12s} {cells}", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2)
        print(f"saved {args.out}")
    else:
        for m in args.models:
            bias_repair(m)


if __name__ == "__main__":
    main()
