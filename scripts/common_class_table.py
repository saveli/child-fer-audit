"""Common-class, chance-normalized child comparison.

Table 3 (tab:childimg) is captioned "8-class, mapped", but the four child datasets do not
share a class inventory:

    RaFD-Kid    0-7   (8 classes)   n=80
    ChildEFES   0-7   (8 classes)   n=158
    NIMH-ChEFS  {0,1,2,4,6}         n=533
    CAFE        0-6   (7 classes)   n=1192

so the columns have different chance levels (1/8 vs 1/5 vs 1/7) and a 15x range in N. Reading
the RaFD .963 -> CAFE .634 decline as a "naturalness
gradient" therefore confounds naturalness with class inventory: part of the drop is
arithmetic. The caption is also simply inaccurate for NIMH and CAFE.

This recomputes the comparison over the classes common to all four sets, adds macro-F1,
chance-normalized accuracy, and participant-level cluster-bootstrap CIs.

Two scorings are reported, because they answer different questions.

  "open"       - score only samples whose TRUE class is common, leave the prediction space at
                 8. This measures the shipped system. But it does not remove the confound:
                 all five models emit over all 8 AffectNet classes regardless of what the
                 dataset contains, so on NIMH (no surprise/disgust/contempt) between 9.8% and
                 37.1% of predictions land on classes that CANNOT be correct, against ~0% on
                 RaFD and ChildEFES. A surprise-biased model is partially credited on CAFE,
                 where surprise is sometimes right, and never on NIMH.

  "restricted" - additionally argmax over the common classes only. This equalises the
                 prediction space and is the clean class-mix comparison.

Note the confound direction: chance is 1/8 everywhere (the prediction space never shrinks),
NOT 1/k of the classes a dataset happens to contain. The narrower inventories DEPRESS a
dataset's score rather than inflating it, so NIMH is penalised by its class mix, and the
RaFD -> CAFE endpoints of the naturalness gradient are barely affected (~0% forfeited mass
at both ends).

LibreFace returns only a hard label, but the restricted argmax needs per-class scores.
The released predictions carry them (logit_0..logit_7 of
predictions/libreface_<dataset>.csv.gz): the PRE-sigmoid outputs of LibreFace's expression
head, replayed on CPU from its cached 512-d penultimate features when the release was
built (argmax identical to pred_label on every row; unlike the saturated post-sigmoid
vector they have no ties). This script reads them from the per-sample files written by
`scripts/join_local.py --write-jsonl` and stops if they are missing (one-hot logits8, e.g.
after re-running eval_model.py yourself) or if any argmax differs from the stored pred_label.

CPU-only, reads <output_root>/predictions/*.jsonl only.
  PYTHONPATH=src:scripts python scripts/common_class_table.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from sklearn.metrics import f1_score


MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
DATASETS = ["rafd", "childefes", "nimh_chefs", "cafe"]
PRETTY = {"rafd": "RaFD-Kid", "childefes": "ChildEFES", "nimh_chefs": "NIMH", "cafe": "CAFE"}
N_BOOT = 2000
LOCAL_NOTE = ("this local rerun contains unsuppressed small cells: keep it local, do not "
              "share or publish it (README section 4.3 lists the release suppression)")


def load(model, ds, sub_of):
    rows = []
    for line in (output_root() / "predictions" / f"{model}_{ds}.jsonl").open():
        r = json.loads(line)
        if r["no_face"] or r["true_label"] is None:
            continue
        rows.append((sub_of.get(r["path"], r["path"]), int(r["true_label"]),
                     int(r["pred_label"]), r.get("logits8"), r["path"]))
    return rows


def restrict_pred(pred, logits, common):
    """Argmax over `common` only. Returns (pred, unresolvable) -- unresolvable is True when
    the model exposes no usable logit on any common class (LibreFace's one-hot outside the
    set), in which case the original prediction is kept and will score as an error."""
    if pred in common:
        return pred, False
    if logits is not None:
        cand = [(logits[c], c) for c in common
                if c < len(logits) and logits[c] is not None]
        if cand:
            return max(cand)[1], False
    return pred, True


def boot_ci(rows, fn, n_boot=N_BOOT, seed=0):
    """Cluster bootstrap over participants."""
    rng = np.random.default_rng(seed)
    by_sub = {}
    for s, t, p in rows:
        by_sub.setdefault(s, []).append((t, p))
    subs = list(by_sub)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(len(subs), size=len(subs), replace=True)
        samp = [tp for i in draw for tp in by_sub[subs[i]]]
        vals.append(fn(samp))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def acc(samp):
    return float(np.mean([t == p for t, p in samp])) if samp else float("nan")


def macro_f1(samp):
    t = [a for a, _ in samp]
    p = [b for _, b in samp]
    return float(f1_score(t, p, average="macro", zero_division=0))


def main():
    from eval_model import load_samples

    samples = {ds: [s for s in load_samples(ds) if s.label is not None] for ds in DATASETS}
    subs = {ds: {s.path: s.subject for s in samples[ds]} for ds in DATASETS}
    data = {(m, ds): load(m, ds, subs[ds]) for m in MODELS for ds in DATASETS}

    # LibreFace: the released class scores (see docstring), never a one-hot
    for ds in DATASETS:
        rows = data[("libreface", ds)]
        if not all(lg is not None and None not in lg for _, _, _, lg, _ in rows):
            raise SystemExit(
                f"libreface {ds}: {output_root() / 'predictions'}/libreface_{ds}.jsonl "
                "has no LibreFace class scores (one-hot logits8). Rebuild it from the "
                "released predictions: python scripts/join_local.py --write-jsonl")
        src, sc = "released scores", {path: lg for _, _, _, lg, path in rows}
        missing = sum(path not in sc for *_, path in rows)
        bad = sum(int(np.argmax(sc[path])) != p for _, _, p, _, path in rows if path in sc)
        if missing or bad:
            raise SystemExit(f"libreface {ds}: {missing} of {len(rows)} rows without scores, "
                             f"{bad} with argmax != pred_label ({src}); refusing to use them")
        print(f"  libreface {ds}: scores from {src}, argmax agreement 1.000 ({len(rows)} rows)")
        data[("libreface", ds)] = [(s_, t, p, [float(v) for v in sc[path]], path)
                                   for s_, t, p, _, path in rows]
    data = {k: [r[:4] for r in v] for k, v in data.items()}   # drop the path

    inv = {ds: sorted({t for _, t, _, _ in data[(MODELS[0], ds)]}) for ds in DATASETS}
    common = sorted(set.intersection(*[set(v) for v in inv.values()]))
    print("class inventories per dataset:")
    for ds in DATASETS:
        print(f"  {PRETTY[ds]:<11} {len(inv[ds])} true classes {inv[ds]}")
    print(f"\ncommon classes: {common}  (k={len(common)})")
    print("chance is 1/8 = 0.125 in the OPEN scoring (models always emit 8 classes) and "
          f"1/{len(common)} = {1/len(common):.3f} under RESTRICTED argmax.\n")

    # forfeited prediction mass: predictions on classes the dataset cannot contain
    print("forfeited prediction mass (predictions on classes absent from the dataset):")
    for ds in DATASETS:
        w = {m: np.mean([p not in set(inv[ds]) for _, _, p, _ in data[(m, ds)]])
             for m in MODELS}
        print(f"  {PRETTY[ds]:<11} " + "  ".join(f"{m[:6]}={w[m]:.3f}" for m in MODELS))
    print()

    chance = 1.0 / len(common)
    out = {"inventories": {ds: inv[ds] for ds in DATASETS}, "common": common,
           "chance_common": chance, "cells": {}}

    cset = set(common)
    for scoring in ("open", "restricted"):
      for metric_name, fn in [("acc", acc), ("macroF1", macro_f1)]:
        print(f"=== [{scoring}] {metric_name}, common classes {common} ===")
        hdr = f"{'model':<13}" + "".join(f"{PRETTY[d]:>22}" for d in DATASETS)
        print(hdr)
        for m in MODELS:
            cells = []
            for ds in DATASETS:
                rows = []
                unres = 0
                for s_, t, p, lg in data[(m, ds)]:
                    if t not in cset:
                        continue
                    if scoring == "restricted":
                        p, u = restrict_pred(p, lg, common)
                        unres += u
                    rows.append((s_, t, p))
                v = fn([(t, p) for _, t, p in rows])
                lo, hi = boot_ci(rows, fn)
                cells.append(f"{v:.3f} [{lo:.2f},{hi:.2f}]")
                out["cells"].setdefault(scoring, {}).setdefault(
                    metric_name, {}).setdefault(m, {})[ds] = dict(
                    value=v, lo=lo, hi=hi, n=len(rows),
                    n_subjects=len({s for s, _, _ in rows}),
                    unresolvable=int(unres))
            print(f"{m:<13}" + "".join(f"{c:>22}" for c in cells))
        print()

    print("\n=== published Table 3 accuracy (all classes each set contains) for comparison ===")
    print(f"{'model':<13}" + "".join(f"{PRETTY[d]:>12}" for d in DATASETS))
    for m in MODELS:
        cells = []
        for ds in DATASETS:
            rows = data[(m, ds)]
            cells.append(acc([(t, p) for _, t, p, _ in rows]))
            out["cells"].setdefault("acc_published", {}).setdefault(m, {})[ds] = dict(
                value=cells[-1], n=len(rows), k_classes=len(inv[ds]))
        print(f"{m:<13}" + "".join(f"{c:>12.3f}" for c in cells))

    print(f"\nN per dataset (common-class subset): " + ", ".join(
        f"{PRETTY[d]}={out['cells']['open']['acc'][MODELS[0]][d]['n']}"
        f"/{out['cells']['open']['acc'][MODELS[0]][d]['n_subjects']}subj" for d in DATASETS))
    unres = {m: {d: out['cells']['restricted']['acc'][m][d]['unresolvable']
                 for d in DATASETS} for m in MODELS}
    print("unresolvable under restricted argmax (kept as errors): " + ", ".join(
        f"{m}={sum(v.values())}" for m, v in unres.items() if sum(v.values())))

    # local rerun: n_subjects not withheld, never the released file
    p = output_root() / "results" / "common_class_table_local.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(f"wrote {p}\n  " + LOCAL_NOTE)


if __name__ == "__main__":
    main()
