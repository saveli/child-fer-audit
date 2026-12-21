"""Evaluate ANY registered affect model on a child dataset (image or video).

Unified successor to eval_emonet.py: picks the model from the registry, runs the
shared eval/runner over the dataset's samples, computes classification or valence
metrics via eval/metrics, and persists a summary JSON + per-sample JSONL (with each
model's auxiliary outputs — AUs/gaze/landmarks — preserved verbatim).

    python scripts/eval_model.py --model emonet8     --dataset rafd
    python scripts/eval_model.py --model emotiefflib  --dataset cafe
    python scripts/eval_model.py --model openface3    --dataset nimh_chefs
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))

import torch

from childaffect.datasets import make_config
from childaffect.eval import metrics as M
from childaffect.eval.runner import Sample, run_model
from childaffect.models import load_model
from childaffect.paths import output_root

torch.backends.cudnn.enabled = False  # cu130 wheel cuDNN mismatch

DATASETS = {  # key -> (module, class)
    "nimh_chefs": ("childaffect.datasets.nimh_chefs", "NIMHChEFS"),
    "cafe": ("childaffect.datasets.cafe", "CAFE"),
    "childefes": ("childaffect.datasets.childefes", "ChildEFES"),
    "rafd": ("childaffect.datasets.rafd", "RaFD"),
    "liris_cse": ("childaffect.datasets.liris_cse", "LirisCSE"),
    "emoreact": ("childaffect.datasets.emoreact", "EmoReact"),
    "abaw": ("childaffect.datasets.abaw", "ABAW"),
}
_VALENCE_DATASETS = {"emoreact", "abaw"}


def load_samples(key: str) -> list[Sample]:
    import importlib
    mod, cls = DATASETS[key]
    Cls = getattr(importlib.import_module(mod), cls)
    ds = Cls(make_config(key))
    out = []
    for r in ds.records:
        s = ds._parse(r)
        out.append(Sample(path=s["path"], label=s["label"], raw_label=s["raw_label"],
                          meta=s["meta"], valence=s.get("valence"),
                          subject=s.get("subject_id")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--mode", choices=["auto", "classification", "valence"], default="auto")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    mode = (("valence" if args.dataset in _VALENCE_DATASETS else "classification")
            if args.mode == "auto" else args.mode)

    samples = load_samples(args.dataset)
    print(f"{args.dataset}: {len(samples)} samples | model={args.model} mode={mode}")

    model = load_model(args.model, device=args.device)
    res = run_model(model, samples, args.dataset, mode=mode,
                    batch_size=args.batch_size, device=args.device, limit=args.limit)

    scored = [r for r in res.records if not r["no_face"]]
    print(f"scored {len(scored)} | no-face {res.no_face} | skipped {res.skipped}")

    summary = {"model": args.model, "dataset": args.dataset, "mode": mode,
               "n_scored": len(scored), "no_face": res.no_face, "skipped": res.skipped,
               "model_scored_classes": model.scored_classes,
               "self_detect": bool(getattr(model, "self_detect", False)),
               "extras_keys": list(getattr(model, "extra_keys", ()))}

    if mode == "valence":
        vt = [r["valence_true"] for r in scored if r["valence_true"] is not None]
        vp = [r["valence_pred"] for r in scored if r["valence_true"] is not None]
        clips = [r["meta"].get("clip") for r in scored if r["valence_true"] is not None]
        vm = M.valence_metrics(vt, vp, clips if any(clips) else None)
        summary["valence"] = vm
        print(f"\n== {args.model} VALENCE on {args.dataset} ==")
        print(f"per-frame: {vm['per_frame']}")
        if "per_clip" in vm:
            print(f"per-clip : {vm['per_clip']} ({vm['clips']} clips)")
        # arousal too (ABAW scores both; mean-CCC is the ABAW-VA metric)
        has_a = any(r["arousal_pred"] is not None and r["meta"].get("arousal_true") is not None
                    for r in scored)
        if has_a:
            sel = [r for r in scored if r["arousal_pred"] is not None
                   and r["meta"].get("arousal_true") is not None]
            am = M.valence_metrics([r["meta"]["arousal_true"] for r in sel],
                                   [r["arousal_pred"] for r in sel],
                                   [r["meta"].get("clip") for r in sel] if any(
                                       r["meta"].get("clip") for r in sel) else None)
            summary["arousal"] = am
            mean_ccc = 0.5 * (vm["per_frame"]["CCC"] + am["per_frame"]["CCC"])
            summary["mean_CCC"] = mean_ccc
            print(f"arousal  : {am['per_frame']}")
            print(f"mean-CCC (V+A)/2 = {mean_ccc:.3f}")
    else:
        y_true = [r["true_label"] for r in scored]
        y_pred = [r["pred_label"] for r in scored]
        raws = [r["true_raw"] for r in scored]
        metas = [r["meta"] for r in scored]
        rep = M.classification_report_dict(y_true, y_pred)
        summary["classification"] = rep
        summary["slices"] = M.meta_slices(y_true, y_pred, metas, raws)
        print(f"\n== {args.model} 8-class on {args.dataset} ==")
        print(f"accuracy {rep['accuracy']:.3f}  balanced {rep['balanced_accuracy']:.3f}  "
              f"macro-F1 {rep['macro_f1']:.3f}")
        print("per-class recall:", {k: round(v, 3) for k, v in rep["per_class_recall"].items()})
        if metas and "clip" in metas[0]:
            cv = M.clip_majority_vote(y_true, y_pred, [m["clip"] for m in metas])
            summary["clip_level"] = cv
            print(f"clip-level (majority vote, {cv['n']} clips): acc {cv['accuracy']:.3f}  "
                  f"balanced {cv['balanced_accuracy']:.3f}  macro-F1 {cv['macro_f1']:.3f}")

    # persist
    results_dir = output_root() / "results"
    preds_dir = output_root() / "predictions"
    results_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    sjson = results_dir / f"{args.model}_{args.dataset}.json"
    sjson.write_text(json.dumps(summary, indent=2))
    pjsonl = preds_dir / f"{args.model}_{args.dataset}.jsonl"
    _jd = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    with pjsonl.open("w") as f:
        for r in res.records:
            f.write(json.dumps({**r, "model": args.model, "dataset": args.dataset},
                               default=_jd) + "\n")
    print(f"\nsaved {sjson}\n      {pjsonl}")


if __name__ == "__main__":
    main()
