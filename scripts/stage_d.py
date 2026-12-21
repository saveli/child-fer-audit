"""Stage d: V/A map on the FINE-TUNED (stage-c) features.

Stage c (scripts/finetune.py) unfroze the backbone on pooled adult+child expression. Its
own jointly-trained V/A head ended at ABAW ~.28, BELOW the native .375 — fine-tuning on
categorical labels perturbed V/A down. Stage d asks the steelman question: if we FREEZE
the fine-tuned backbone and train a FRESH V/A map (features->V/A and probs->V/A, the stage-b
routes) on full adult V/A, do the *moved* features carry V/A better than the native head?

Premise check: stage c moved features AWAY from V/A discriminativeness, so d should NOT beat
.375 — but a clean number closes the V/A story against "did you retrain V/A on the aligned
features?". Identical map protocol to scripts/diag_va_channel.py (Ridge alpha=10, CCC), only
the feature/probs source is the stage-c checkpoint instead of the native backbone.

Bars: native head ABAW .375 | stage-b probs (native feats) .250 | stage-c joint V/A head .28.

Run (GPU):
    PYTHONPATH=src python scripts/stage_d.py \
        --ckpt outputs/finetune/emotiefflib_last_block_best.pt
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import torch

from finetune import FineTuneNet, CropTransform, FaceSet, an8_perm, build_splits, ccc
from childaffect.models import load_model

torch.backends.cudnn.enabled = False  # CUDA 13.0 wheel cuDNN mismatch (see README section 1)


@torch.no_grad()
def extract(net, perm, samples, name, model, tf, dev, bs=128, cap=20000):
    """Forward Samples through the fine-tuned net → (features[N,1280], probs[N,8],
    valence[N], arousal[N]). probs = softmax of AN8-perm'd logits from the FT head."""
    if cap and len(samples) > cap:
        rng = np.random.RandomState(0)
        samples = [samples[i] for i in sorted(rng.choice(len(samples), cap, replace=False))]
    ds = FaceSet(samples, model, name, tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    # FaceSet drops bad samples by re-indexing, so capture labels via the loader, not samples.
    feats, probs, val, aro = [], [], [], []
    # tap backbone output (pre-head) via the same split finetune uses
    for x, _, v, a in loader:
        x = x.to(dev)
        f = net.backbone(x)                      # [N,1280]
        o = net.head(f)                          # [N,10]
        p = torch.softmax(o[:, :8][:, perm], dim=1)
        feats.append(f.cpu().numpy()); probs.append(p.cpu().numpy())
        val += v.tolist(); aro += a.tolist()
    return (np.concatenate(feats), np.concatenate(probs),
            np.asarray(val, np.float64), np.asarray(aro, np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"

    model = load_model(args.model, device=dev)
    rec = model.rec
    perm = an8_perm(model)
    tf = CropTransform(rec, getattr(model, "input_size", 224))

    net = FineTuneNet(rec, "last_block").to(dev)
    sd = torch.load(args.ckpt, map_location=dev)
    net.load_state_dict(sd)
    net.eval()
    print(f"loaded stage-c ckpt {args.ckpt}")

    adult_tr, adult_val, child_tr, child_te, abaw, emoreact = build_splits(model)
    # Train the V/A map on AffectNet (val sample = clean adult V/A, same source as stage b's
    # in-domain); cross-domain test on ABAW. (adult_val carries V/A; child sets have none.)
    N = extract(net, perm, adult_val, "affectnet", model, tf, dev)
    A = extract(net, perm, abaw, "abaw", model, tf, dev)
    print(f"affectnet feats {N[0].shape} | abaw feats {A[0].shape}")

    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    Xn_f, Pn, Vn, An = N
    Xa_f, Pa, Va, Aa = A
    sc = StandardScaler().fit(Xn_f)
    reps = {
        "features": (sc.transform(Xn_f), sc.transform(Xa_f)),
        "probs":    (Pn, Pa),
    }
    print("\n== stage d: V/A map on FINE-TUNED features (Ridge a=10, CCC) ==")
    print(f"{'route':10} {'axis':8} {'AN-in':>7} {'ABAW':>7}")
    for axis, (yn, ya) in (("valence", (Vn, Va)), ("arousal", (An, Aa))):
        m = np.isfinite(yn)
        ma = np.isfinite(ya)
        for rep, (Rtr, Rte) in reps.items():
            reg = Ridge(alpha=10.0).fit(Rtr[m], yn[m])
            c_in = ccc(yn[m], reg.predict(Rtr[m]))
            c_ab = ccc(ya[ma], reg.predict(Rte[ma])) if ma.any() else float("nan")
            print(f"{rep:10} {axis:8} {c_in:7.3f} {c_ab:7.3f}")

    # native-style anchor: the FT head's OWN V/A columns (reproduces the stage-c ~.28)
    @torch.no_grad()
    def ft_head_va(samples, name):
        ds = FaceSet(samples, model, name, tf)
        loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)
        vt, vp, at, ap = [], [], [], []
        for x, _, v, a in loader:
            f = net.backbone(x.to(dev)); o = net.head(f)
            vt += v.tolist(); vp += o[:, 8].cpu().tolist()
            at += a.tolist(); ap += o[:, 9].cpu().tolist()
        return ccc(vt, vp), ccc(at, ap)
    hv, ha = ft_head_va(abaw, "abaw")
    print(f"\nFT head own V/A on ABAW: v={hv:.3f} a={ha:.3f}  (anchor vs stage-c ~.28)")
    print("bars: native head .375/.295 | stage-b probs(native feats) .250 | stage-c joint .28")


if __name__ == "__main__":
    main()
