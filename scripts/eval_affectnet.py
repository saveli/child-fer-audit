"""Evaluate ANY registered model on the STANDARD AffectNet-8 validation set.

This is the fair cross-model comparison baseline. The official AffectNet test labels
were never released, so every modern FER paper (EmotiEffLib/OpenFace3/DDAMFN/LibreFace)
reports on the validation set: 500/class × 8 = 4000 imgs, NO cleaning, single-crop, no
TTA. We replicate that here for all models via each model's native preprocessing.

`cleaned=False` is REQUIRED — the loader defaults cleaned=True (drops
expression_correct==False → 2371 imgs), which is EmoNet's protocol, not the standard
benchmark. EmoNet's headline 0.75 lives in reproduce_emonet_affectnet.py (cleaned 2733
test subset + flip-TTA) and is NOT comparable to the raw-4000 numbers produced here.

    python scripts/eval_affectnet.py --model emonet8
    python scripts/eval_affectnet.py --model ddamfn
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch

from childaffect.datasets import make_config
from childaffect.datasets.affectnet import AffectNet
from childaffect.eval import metrics as M
from childaffect.eval.runner import Sample, run_model
from childaffect.models import load_model
from childaffect.paths import output_root

torch.backends.cudnn.enabled = False  # cu130 wheel cuDNN mismatch


def load_affectnet(subset="val", cleaned=False) -> list[Sample]:
    ds = AffectNet(make_config("affectnet", extra={"subset": subset, "cleaned": cleaned}))
    out = []
    for k in ds.records:
        s = ds._parse(k)
        meta = dict(s["meta"])
        meta.pop("landmarks_fan", None)  # huge + non-serializable; bbox_fan suffices for crop
        bb = meta.get("bbox_fan")
        if bb is not None and hasattr(bb, "tolist"):
            meta["bbox_fan"] = bb.tolist()
        meta["arousal_true"] = s.get("arousal")
        out.append(Sample(path=s["path"], label=s["label"], raw_label=s["raw_label"],
                          meta=meta, valence=s.get("valence")))
    return out


def _va_metrics(true, pred):
    from emonet.metrics import CCC, PCC, RMSE, SAGR
    t, p = np.asarray(true, np.float32), np.asarray(pred, np.float32)
    return {"CCC": float(CCC(t, p)), "PCC": float(PCC(t, p)),
            "RMSE": float(RMSE(t, p)), "SAGR": float(SAGR(t, p)), "n": int(len(t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", default="val")
    ap.add_argument("--cleaned", action="store_true",
                    help="apply EmoNet expression_correct cleaning (default OFF = standard benchmark)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N samples (for chunked runs in fresh processes)")
    args = ap.parse_args()

    samples = load_affectnet(args.subset, cleaned=args.cleaned)
    if args.offset:
        samples = samples[args.offset:]
    print(f"AffectNet {args.subset} (cleaned={args.cleaned}): {len(samples)} imgs "
          f"(offset {args.offset}) | model={args.model}")

    model = load_model(args.model, device=args.device)
    res = run_model(model, samples, "affectnet", mode="classification",
                    batch_size=args.batch_size, device=args.device, limit=args.limit)
    scored = [r for r in res.records if not r["no_face"]]
    print(f"scored {len(scored)} | no-face {res.no_face}")

    y_true = [r["true_label"] for r in scored]
    y_pred = [r["pred_label"] for r in scored]
    rep = M.classification_report_dict(y_true, y_pred)

    # AffectNet-7 = exclude contempt (class 7) samples, the way DDAMFN/EmotiEffLib report 7-cls
    idx7 = [i for i, t in enumerate(y_true) if t != 7]
    acc7 = float(np.mean([y_true[i] == y_pred[i] for i in idx7])) if idx7 else None

    summary = {"model": args.model, "set": f"affectnet_{args.subset}", "cleaned": args.cleaned,
               "n_scored": len(scored), "no_face": res.no_face,
               "accuracy8": rep["accuracy"], "balanced8": rep["balanced_accuracy"],
               "macro_f1_8": rep["macro_f1"], "accuracy7_no_contempt": acc7,
               "per_class_recall": rep["per_class_recall"],
               "model_scored_classes": model.scored_classes}

    print(f"\n== {args.model} on AffectNet-8 {args.subset} (raw {len(scored)}) ==")
    print(f"acc8 {rep['accuracy']:.4f}  balanced8 {rep['balanced_accuracy']:.4f}  "
          f"macroF1 {rep['macro_f1']:.4f}  acc7(no-contempt) {acc7:.4f}")

    # valence/arousal for models that emit them (EmoNet, EmotiEffLib)
    has_v = any(r["valence_pred"] is not None for r in scored)
    if has_v:
        vt = [r["valence_true"] for r in scored if r["valence_pred"] is not None]
        vp = [r["valence_pred"] for r in scored if r["valence_pred"] is not None]
        summary["valence"] = _va_metrics(vt, vp)
        print(f"valence: {summary['valence']}")
    has_a = any(r["arousal_pred"] is not None for r in scored)
    if has_a:
        at = [r["meta"]["arousal_true"] for r in scored if r["arousal_pred"] is not None]
        ap_ = [r["arousal_pred"] for r in scored if r["arousal_pred"] is not None]
        summary["arousal"] = _va_metrics(at, ap_)
        print(f"arousal: {summary['arousal']}")

    rd = output_root() / "results"
    pd = output_root() / "predictions"
    rd.mkdir(parents=True, exist_ok=True)
    pd.mkdir(parents=True, exist_ok=True)
    tag = "cleaned" if args.cleaned else "raw"
    suffix = f"_off{args.offset}" if args.offset or args.limit else ""
    sjson = rd / f"anval_{args.model}_{tag}{suffix}.json"
    sjson.write_text(json.dumps(summary, indent=2))
    _jd = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    with (pd / f"anval_{args.model}_{tag}{suffix}.jsonl").open("w") as f:
        for r in res.records:
            f.write(json.dumps({**r, "model": args.model, "set": f"affectnet_{args.subset}"},
                               default=_jd) + "\n")
    print(f"\nsaved {sjson}")


if __name__ == "__main__":
    main()
