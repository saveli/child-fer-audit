"""Scoring helpers shared by every model's eval (factored out of the old eval_emonet.py).

Pure functions: arrays/lists in, JSON-serializable dicts out. No model or dataset
knowledge here. The canonical label space is AffectNet-8 (see ..labels).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, recall_score)

from ..labels import IDX_TO_NAME


def classification_report_dict(y_true, y_pred) -> dict:
    """Overall accuracy / balanced-acc / macro-F1 / per-class recall / confusion.

    Scored over the true classes PRESENT in y_true (so datasets missing a class
    aren't penalised for it). Confusion rows = present true classes, cols = 0..7.
    ``macro_f1`` averages F1 over the true classes only; ``macro_f1_present`` (the paper's
    tables) over the classes present in the true OR the predicted labels, so a predicted
    class that never occurs counts with F1 = 0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = sorted(set(y_true.tolist()))
    names = [IDX_TO_NAME[c] for c in present]
    rec = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(8)))[present]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present,
                                   average="macro", zero_division=0)),
        "macro_f1_present": float(f1_score(
            y_true, y_pred, labels=sorted(set(y_true.tolist()) | set(y_pred.tolist())),
            average="macro", zero_division=0)),
        "classes_present": names,
        "per_class_recall": dict(zip(names, [float(r) for r in rec])),
        "confusion": {names[i]: cm[i].tolist() for i in range(len(present))},
    }


def slice_acc(y_true, y_pred, grouper) -> dict:
    """Accuracy + count grouped by an arbitrary key sequence (demographic / true emotion).

    None / NaN keys collapse to "None". Returns {key: (acc, n)} sorted by key.
    """
    g = defaultdict(lambda: [0, 0])
    for t, p, key in zip(y_true, y_pred, grouper):
        k = "None" if key is None or (isinstance(key, float) and np.isnan(key)) else str(key)
        g[k][0] += int(t == p)
        g[k][1] += 1
    return {k: (c / n, n) for k, (c, n) in sorted(g.items())}


def meta_slices(y_true, y_pred, metas, raws, max_card: int = 25) -> dict:
    """All slices: by true emotion (raw labels) + by each low-cardinality meta field.

    Skips meta fields with > max_card distinct values (e.g. clip ids).
    """
    out = {"true_emotion": {k: [round(a, 4), n] for k, (a, n) in
                            slice_acc(y_true, y_pred, raws).items()}}
    if not metas:
        return out
    for field in metas[0].keys():
        vals = [m.get(field) for m in metas]
        if len({str(v) for v in vals}) > max_card:
            continue
        out[field] = {k: [round(a, 4), n] for k, (a, n) in
                      slice_acc(y_true, y_pred, vals).items()}
    return out


def clip_majority_vote(y_true, y_pred, clip_ids) -> dict:
    """Aggregate per-frame preds → one majority-vote pred per clip, then score.

    Returns the clip-level classification report (the meaningful metric for video).
    """
    by_clip = defaultdict(list)
    clip_true = {}
    for t, p, c in zip(y_true, y_pred, clip_ids):
        by_clip[c].append(p)
        clip_true[c] = t
    ct, cp = [], []
    for c, preds in by_clip.items():
        ct.append(clip_true[c])
        cp.append(max(set(preds), key=preds.count))
    return classification_report_dict(ct, cp)


def valence_metrics(val_true, val_pred, clip_ids=None) -> dict:
    """CCC / PCC / RMSE for valence regression, per-frame and (if clip_ids) per-clip mean.

    Uses upstream emonet.metrics so numbers match the AffectNet reproduction exactly.
    """
    from emonet.metrics import CCC, PCC, RMSE
    vt = np.asarray(val_true, np.float32)
    vp = np.asarray(val_pred, np.float32)
    out = {"frames": int(len(vt)),
           "per_frame": {"CCC": float(CCC(vt, vp)), "PCC": float(PCC(vt, vp)),
                         "RMSE": float(RMSE(vt, vp))}}
    if clip_ids is not None:
        cv = defaultdict(list)
        ctrue = {}
        for t, p, c in zip(vt, vp, clip_ids):
            cv[c].append(p)
            ctrue[c] = t
        cvt = np.asarray([ctrue[c] for c in cv], np.float32)
        cvp = np.asarray([float(np.mean(v)) for v in cv.values()], np.float32)
        out["clips"] = int(len(cvt))
        out["per_clip"] = {"CCC": float(CCC(cvt, cvp)), "PCC": float(PCC(cvt, cvp)),
                           "RMSE": float(RMSE(cvt, cvp))}
    return out
