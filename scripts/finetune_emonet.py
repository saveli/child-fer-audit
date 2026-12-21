"""Stage-c corroboration on a SECOND architecture — EmoNet backbone fine-tune.

The stage-c fine-tune (scripts/finetune.py) failed on EmotiEffLib (strong native V/A, mean-CCC
.335): unfreezing the backbone beat neither the native V/A head nor the frozen-head expr fix.
This script repeats the identical check on EmoNet — a structurally different net (hourglass
landmark trunk → emotion path) with native V/A — to show the negative is architecture-general,
not an EmotiEffLib quirk. Same recipe: unfreeze last emotion ConvBlock + head, pooled
adult+child expression, AffectNet rehearsal, masked adult-only V/A, eval each epoch on held-out
adults + children (expr) and ABAW (V/A) vs the native head.

EmoNet native V/A is WEAK cross-domain (ABAW v.209/a.185, mean-CCC .197 — far below EmotiEffLib's
.335), so the V/A bar here is low; the load-bearing corroboration is the EXPRESSION axis (does FT
beat the frozen-head fix? — on EmotiEffLib it did not).

LICENSE: upstream EmoNet is CC BY-NC-ND 4.0 (NoDerivatives). Fine-tuning produces a derivative.
This is an INTERNAL, non-commercial research robustness check; NO fine-tuned weights are
redistributed and the paper reports only an aggregate negative number. Keep weights local.

EmoNet preprocessing = its own DataAugmentor(256) FAN crop (NOT ImageNet-224); label order is
already AffectNet-8 (no permutation). Head emo_fc_2 outputs 10 = [8 expr | valence | arousal].

Run (GPU):
    PYTHONPATH=src python scripts/finetune_emonet.py --epochs 4 --lr 1e-4 --va_every 2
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

from improve_ab import CHILD, ccc
from finetune import build_splits
from childaffect.eval.runner import _load_rgb, _detection_for
from childaffect.models import load_model
from childaffect.datasets.abaw import _retry_io

torch.backends.cudnn.enabled = False  # CUDA 13.0 wheel cuDNN mismatch (FAN/forward crash otherwise)
SEED = 0


class EmoNetFaceSet(torch.utils.data.Dataset):
    """Like finetune.FaceSet but EmoNet's preprocess already returns a CHW tensor (its own
    256 FAN crop + ToTensor), so no extra transform."""
    def __init__(self, samples, model, dataset):
        self.s, self.model, self.dataset = samples, model, dataset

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
        x = self.model.preprocess(Image.fromarray(img), det)   # CHW float tensor (256)
        y = s.label if s.label is not None else -1
        v = s.valence if s.valence is not None else float("nan")
        a = (s.meta or {}).get("arousal_true", float("nan"))
        return x, int(y), float(v), float(a)


class EmoNetFT(nn.Module):
    """Wrap upstream EmoNet; expose (logits8, valence, arousal). Unfreeze last emotion
    ConvBlock (emo_net_2[6]) + head (emo_fc_2); everything else frozen."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        for p in self.net.parameters():
            p.requires_grad = False
        for p in self.net.emo_net_2[6].parameters():   # last ConvBlock before avg_pool
            p.requires_grad = True
        for p in self.net.emo_fc_2.parameters():        # the 256->128->10 head
            p.requires_grad = True

    def forward(self, x):
        o = self.net(x)
        return o["expression"], o["valence"].squeeze(-1), o["arousal"].squeeze(-1)


@torch.no_grad()
def eval_expr(net, loader, dev):
    net.eval(); correct = tot = 0
    for x, y, _, _ in loader:
        lg, _, _ = net(x.to(dev))
        pred = lg.argmax(1).cpu()          # EmoNet already in AN8 order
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
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--va_weight", type=float, default=1.0)
    ap.add_argument("--va_every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(output_root() / "finetune"))
    args = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = args.device if torch.cuda.is_available() else "cpu"
    Path(args.out).mkdir(parents=True, exist_ok=True)

    model = load_model("emonet8", device=dev)
    print(f"== finetune c (EmoNet) | lr={args.lr} epochs={args.epochs} ==")

    adult_tr, adult_val, child_tr, child_te, abaw, _ = build_splits(model)
    print(f"adult_tr={len(adult_tr)} adult_val={len(adult_val)} child_tr={len(child_tr)} "
          f"abaw={len(abaw)}")

    def dl(s, name, sh):
        return torch.utils.data.DataLoader(EmoNetFaceSet(s, model, name), batch_size=args.bs,
                                           shuffle=sh, num_workers=args.workers,
                                           pin_memory=True, drop_last=sh)

    train_loader = dl(adult_tr + child_tr, "mixed", True)
    val_loader = dl(adult_val, "affectnet", False)
    child_loaders = {k: dl(v, k, False) for k, v in child_te.items()}
    abaw_loader = dl(abaw, "abaw", False)

    net = EmoNetFT(model.net).to(dev)
    ntrain = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"trainable params: {ntrain/1e6:.3f}M")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)

    # epoch-0 sanity: untrained net should match native zero-shot (no head re-init here —
    # we train the native head in place, so ep0 == native EmoNet by construction).
    for ep in range(args.epochs):
        net.train(); t0 = time.time()
        for x, y, v, a in train_loader:
            x, y = x.to(dev), y.to(dev)
            v, a = v.to(dev).float(), a.to(dev).float()
            lg, pv, pa = net(x)
            mexp = y >= 0
            loss = F.cross_entropy(lg[mexp], y[mexp]) if mexp.any() else 0.0 * lg.sum()
            mv, ma = torch.isfinite(v), torch.isfinite(a)
            if mv.any():
                loss = loss + args.va_weight * F.mse_loss(pv[mv], v[mv])
            if ma.any():
                loss = loss + args.va_weight * F.mse_loss(pa[ma], a[ma])
            opt.zero_grad(); loss.backward(); opt.step()
        adv = eval_expr(net, val_loader, dev)
        cacc = {k: eval_expr(net, child_loaders[k], dev) for k in CHILD}
        if ep % args.va_every == 0 or ep == args.epochs - 1:
            ab_v, ab_a = eval_va(net, abaw_loader, dev)
            va_str = f" | ABAW v/a={ab_v:.3f}/{ab_a:.3f}"
        else:
            va_str = " | (V/A skipped)"
        print(f"ep{ep} {time.time()-t0:5.0f}s adultVal={adv:.3f} "
              + " ".join(f"{k[:5]}={cacc[k]:.3f}" for k in CHILD) + va_str, flush=True)
        torch.save(net.state_dict(), Path(args.out) / "emonet8_last_block_best.pt")
    print("GATE (EmoNet): native V/A ABAW v.209/a.185; frozen-head expr cafe.865 nimh.914. "
          "Beat V/A or expr to matter.")


if __name__ == "__main__":
    main()
