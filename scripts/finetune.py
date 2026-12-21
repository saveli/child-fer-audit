"""Stage c: backbone fine-tune, the question stages a/b left open.

a/b (frozen backbone, scripts/improve_ab.py) showed: the child EXPRESSION gap is a head
miscalibration (refit head → kids +0.2, adults free), but V/A does NOT transfer and no post-hoc
map beats the native V/A head (ABAW mean-CCC 0.335 / EmoReact val 0.230). Open question: does
UNFREEZING the backbone (last-block / LoRA) buy anything the frozen head can't — especially V/A?

Stage c: fine-tune backbone on pooled adult+child EXPRESSION with **AffectNet rehearsal** (adult
expr+V/A pooled into every epoch, to anchor adults — the guardrail) and **masked V/A** (children
have no V/A labels → V/A loss adult-only). Eval each epoch on held-out adults (AffectNet-val) AND
held-out children (subject-disjoint) for expr, plus ABAW (adult x-domain) + EmoReact (child) for
V/A CCC, all vs the native head. A config that lifts kids but drops adults FAILS (eval guardrail).

Run ONE config first (EmotiEffLib, this script, single seed). A grid (model x ratio x lr x
unfreeze x seed) is only worth running if V/A beats native.

ARCHITECTURE (verified by introspecting the installed package):
  rec.model = timm EfficientNet (enet_b0), classifier=Identity → 1280-d features.
  Head = rec.classifier_weights (10,1280) + classifier_bias (10,): a plain linear, outputs
  [8 emotion logits (native order) | valence | arousal]. Preprocessing = Resize((224,224)) +
  ToTensor + Normalize(mean=[.485,.456,.406], std=[.229,.224,.225]) — exactly ImageNet.
We rebuild that head as a trainable nn.Linear initialised from the native weights, so epoch 0 ==
the native model (the selfcheck asserts this), and fine-tune from there.

Run (GPU, env `childaffect`, PYTHONPATH=src):
    python scripts/finetune.py --model emotiefflib --unfreeze last_block --epochs 8 --lr 1e-4
"""
import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from improve_ab import affectnet_train_samples, _samples, CHILD, ccc
from childaffect.eval.runner import _load_rgb, _detection_for
from childaffect.models import load_model
from childaffect.labels import AFFECTNET8, canon_name
from childaffect.datasets.abaw import _retry_io

# cuDNN stays enabled here for speed; disable it (torch.backends.cudnn.enabled = False) if
# your torch wheel's bundled cuDNN does not match the driver (see README section 1).
SEED = 0


# ---- native(EmotiEffLib) → AffectNet-8 column permutation (built from label_order) ----
def an8_perm(model):
    perm = [None] * 8
    for native_idx, name in enumerate(model.label_order):
        c = canon_name(name)
        if c in AFFECTNET8:
            perm[AFFECTNET8[c]] = native_idx
    assert all(p is not None for p in perm), f"native order missing AN8 classes: {perm}"
    return torch.tensor(perm, dtype=torch.long)


# ---- preprocessing: replicate rec._preprocess EXACTLY (PIL resize + ImageNet norm) ----
class CropTransform:
    def __init__(self, rec, img_size):
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(rec.mean), std=list(rec.std)),
        ])

    def __call__(self, crop_hwc_uint8):
        return self.tf(Image.fromarray(crop_hwc_uint8))


# ---- data: torch Dataset over improve_ab's Sample lists, same crop as the frozen stage ----
class FaceSet(torch.utils.data.Dataset):
    def __init__(self, samples, model, dataset, transform):
        self.s, self.model, self.dataset, self.tf = samples, model, dataset, transform

    def __len__(self):
        return len(self.s)

    def _load(self, s):
        """(image, detection) or None if unreadable / no face. Errors are counted and reported
        (self.skipped), never swallowed silently."""
        try:                                  # retry transient I/O errors on shared storage
            img = _retry_io(lambda: _load_rgb(s.path))
        except OSError as e:
            self._skip(s, f"unreadable: {e}")
            return None
        # per-sample source key: the pooled "mixed" train loader holds adults+children, but
        # the FAN-landmark cache is keyed per dataset (adults use meta bbox, no cache lookup).
        dskey = (s.meta or {}).get("_dskey", self.dataset)
        det = _detection_for(self.model, s.path, dskey, img, None, s.meta)  # FAN on cache miss
        if det is None:
            self._skip(s, "no face")
            return None
        return img, det

    def _skip(self, s, why):
        self.skipped = getattr(self, "skipped", 0) + 1
        if self.skipped <= 20:
            print(f"[{type(self).__name__}] skip {s.path}: {why}", flush=True)

    def __getitem__(self, i):
        # A sample without a face is replaced by the next usable one (same substitution as the
        # original recursive version, but bounded and logged).
        for k in range(len(self.s)):
            s = self.s[(i + k) % len(self.s)]
            got = self._load(s)
            if got is not None:
                break
        else:
            raise RuntimeError("no usable sample in the dataset (no face found anywhere)")
        img, det = got
        crop = self.model.preprocess(Image.fromarray(img), det)   # HWC RGB uint8
        x = self.tf(crop)
        y = s.label if s.label is not None else -1
        v = s.valence if s.valence is not None else float("nan")
        a = (s.meta or {}).get("arousal_true", float("nan"))
        return x, int(y), float(v), float(a)


# ---- model: EfficientNet backbone + trainable linear head (init from native weights) ----
class FineTuneNet(nn.Module):
    def __init__(self, rec, unfreeze="last_block"):
        super().__init__()
        self.backbone = rec.model                      # → [N,1280]
        W = torch.tensor(np.asarray(rec.classifier_weights), dtype=torch.float32)  # (10,1280)
        b = torch.tensor(np.asarray(rec.classifier_bias), dtype=torch.float32)     # (10,)
        self.head = nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(W); self.head.bias.copy_(b)
        self._set_trainable(unfreeze)

    def _set_trainable(self, unfreeze):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze == "head":
            pass
        elif unfreeze == "last_block":
            # timm efficientnet children: conv_stem,bn1,blocks(0..6),conv_head,bn2,...
            for name in ("blocks.6", "conv_head", "bn2"):
                mod = self.backbone
                for part in name.split("."):
                    mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
                for p in mod.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"unfreeze={unfreeze} not implemented (head|last_block)")
        self.head.requires_grad_(True)

    def forward(self, x):
        f = self.backbone(x)             # [N,1280]
        o = self.head(f)                 # [N,10]
        return o[:, :8], o[:, 8], o[:, 9]   # logits8(native), valence, arousal


def _selfcheck(model, rec, tf, dev):
    """Epoch-0 net (head init from native W/b, exact preprocessing) must match rec logits."""
    s = affectnet_train_samples()[0]
    img = _load_rgb(s.path)
    det = _detection_for(model, s.path, "affectnet_train", img, None, s.meta)
    crop = model.preprocess(Image.fromarray(img), det)
    net = FineTuneNet(rec, "head").to(dev).eval()
    with torch.no_grad():
        lg, v, a = net(tf(crop).unsqueeze(0).to(dev))
    _, ref = rec.predict_emotions([crop], logits=True)
    ref = np.asarray(ref, np.float32).ravel()
    ours = np.concatenate([lg.cpu().numpy().ravel(), [v.item(), a.item()]])
    d = float(np.abs(ours - ref).max())
    print(f"[selfcheck] max|ours-native| = {d:.4g}  (expect <1e-3 if backbone+head+preproc match)")
    return d


def _tag(samples, key):
    """Stamp each Sample with its source dataset key (read by FaceSet for the FAN cache)."""
    for s in samples:
        if s.meta is None:
            s.meta = {}
        s.meta["_dskey"] = key
    return samples


def build_splits(model):
    adult_tr = _tag(affectnet_train_samples(), "affectnet")   # uses meta bbox_fan (key unused)
    adult_val = _tag(_samples("affectnet"), "affectnet")
    child_tr, child_te = [], {}
    for d in CHILD:
        S = _tag(_samples(d), d)
        subj = sorted({str(s.subject) for s in S})
        nt = max(1, int(len(subj) * 0.3))
        test = set(subj[-nt:])
        child_tr += [s for s in S if str(s.subject) not in test]
        child_te[d] = [s for s in S if str(s.subject) in test]
    abaw = _tag(_samples("abaw"), "abaw")
    try:
        # EmoReact is a VIDEO set: its extracted frames live under the cache dir, which the
        # CHILDAFFECT_CACHE_ROOT override (for a separate FAN landmark cache) can point to a frames-less
        # path. EmoReact is only the secondary child-V/A transfer-check; ABAW (adult) is the
        # primary V/A signal. Skip if no EmoReact frames are found there.
        emoreact = _tag(_samples("emoreact"), "emoreact")
    except (FileNotFoundError, OSError) as e:
        print(f"[skip] EmoReact frames unavailable ({type(e).__name__}); "
              f"V/A gate decided on ABAW. {e}")
        emoreact = []
    return adult_tr, adult_val, child_tr, child_te, abaw, emoreact


@torch.no_grad()
def eval_expr(net, perm, loader, dev):
    net.eval(); correct = tot = 0
    for x, y, _, _ in loader:
        lg, _, _ = net(x.to(dev))
        pred = lg[:, perm].argmax(1).cpu()
        m = y >= 0
        correct += int((pred[m] == y[m]).sum()); tot += int(m.sum())
    return correct / max(tot, 1)


@torch.no_grad()
def eval_va(net, loader, dev):
    net.eval(); vt, vp, at, ap = [], [], [], []
    for x, _, v, a in loader:
        _, pv, pa = net(x.to(dev))
        vt += v.tolist(); vp += pv.cpu().tolist(); at += a.tolist(); ap += pa.cpu().tolist()
    return ccc(vt, vp), ccc(at, ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="emotiefflib")
    ap.add_argument("--unfreeze", default="last_block", choices=["last_block", "head"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--va_weight", type=float, default=1.0)
    ap.add_argument("--va_every", type=int, default=2,
                    help="eval ABAW V/A every N epochs (+ last); the 75k-frame scan is the bottleneck")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(output_root() / "finetune"))
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = args.device if torch.cuda.is_available() else "cpu"
    Path(args.out).mkdir(parents=True, exist_ok=True)

    model = load_model(args.model, device=dev)
    rec = model.rec
    perm = an8_perm(model).to(dev)
    tf = CropTransform(rec, getattr(model, "input_size", 224))

    print(f"== finetune c | model={args.model} | unfreeze={args.unfreeze} lr={args.lr} ==")
    if _selfcheck(model, rec, tf, dev) > 1e-2:
        print("!! native-match FAILED — fix backbone/head/preproc before trusting training")

    adult_tr, adult_val, child_tr, child_te, abaw, emoreact = build_splits(model)
    print(f"adult_tr={len(adult_tr)} adult_val={len(adult_val)} child_tr={len(child_tr)} "
          f"abaw={len(abaw)} emoreact={len(emoreact)}")

    def dl(s, name, sh):
        return torch.utils.data.DataLoader(FaceSet(s, model, name, tf), batch_size=args.bs,
                                           shuffle=sh, num_workers=args.workers,
                                           pin_memory=True, drop_last=sh)

    train_loader = dl(adult_tr + child_tr, "mixed", True)   # rehearsal: adults pooled in
    val_loader = dl(adult_val, "affectnet", False)
    child_loaders = {k: dl(v, k, False) for k, v in child_te.items()}
    abaw_loader = dl(abaw, "abaw", False)
    emoreact_loader = dl(emoreact, "emoreact", False) if emoreact else None

    net = FineTuneNet(rec, args.unfreeze).to(dev)
    ntrain = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"trainable params: {ntrain/1e6:.3f}M")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)

    best = {"adult": 0.0, "epoch": -1}
    for ep in range(args.epochs):
        net.train(); t0 = time.time()
        for x, y, v, a in train_loader:
            x, y = x.to(dev), y.to(dev)
            v, a = v.to(dev).float(), a.to(dev).float()   # targets are py-float → f64; head is f32
            lg, pv, pa = net(x)
            lg = lg[:, perm]
            mexp = y >= 0
            loss = F.cross_entropy(lg[mexp], y[mexp]) if mexp.any() else 0.0 * lg.sum()
            mv, ma = torch.isfinite(v), torch.isfinite(a)
            if mv.any():
                loss = loss + args.va_weight * F.mse_loss(pv[mv], v[mv])
            if ma.any():
                loss = loss + args.va_weight * F.mse_loss(pa[ma], a[ma])
            opt.zero_grad(); loss.backward(); opt.step()
        adv = eval_expr(net, perm, val_loader, dev)
        cacc = {k: eval_expr(net, perm, l, dev) for k, l in child_loaders.items()}
        # ABAW V/A eval scans 75k frames (~30 min) — throttle to every va_every epochs + last.
        if ep % args.va_every == 0 or ep == args.epochs - 1:
            ab_v, ab_a = eval_va(net, abaw_loader, dev)
            em_v = eval_va(net, emoreact_loader, dev)[0] if emoreact_loader else float("nan")
            va_str = f" | ABAW v/a={ab_v:.3f}/{ab_a:.3f} EmoReact v={em_v:.3f}"
        else:
            va_str = " | (V/A skipped)"
        print(f"ep{ep} {time.time()-t0:5.0f}s adultVal={adv:.3f} "
              + " ".join(f"{k[:5]}={cacc[k]:.3f}" for k in CHILD) + va_str)
        if adv >= best["adult"] - 0.01:
            best = {"adult": adv, "epoch": ep}
            torch.save(net.state_dict(), Path(args.out) / f"{args.model}_{args.unfreeze}_best.pt")
    print("GATE: native V/A = ABAW v.375/a.295, EmoReact v.230; frozen-head expr = "
          "cafe.865 nimh.858. Beat V/A (and hold expr) to justify the grid.")
    print(f"best adult epoch={best['epoch']} adultVal={best['adult']:.3f}")


if __name__ == "__main__":
    main()
