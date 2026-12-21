"""Reproduce upstream EmoNet's reported AffectNet numbers.

Replicates `external/emonet/test.py` EXACTLY (same AffectNet dataset, DataAugmentor 256
crop, flip-averaged eval, same metrics) but:
  - resolves paths via childaffect.paths (no hardcoded ~/datasets)
  - disables cuDNN (the torch CUDA 13.0 wheel's bundled cuDNN did not match our driver)

Upstream reported (8-class, cleaned test): ACC 0.75 | Valence CCC 0.82 | Arousal CCC 0.75
                       (5-class):          ACC 0.82 | Valence CCC 0.90 | Arousal CCC 0.80

Run:  python scripts/reproduce_emonet_affectnet.py --nclasses 8
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "external" / "emonet"))
sys.path.insert(0, str(REPO / "src"))

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from emonet.models import EmoNet
from emonet.data import AffectNet
from emonet.data_augmentation import DataAugmentor
from emonet.metrics import CCC, PCC, RMSE, SAGR, ACC
from emonet.evaluation import evaluate_flip

from childaffect.paths import dataset_path

# cu130 wheel: cuDNN sublibrary version mismatch → disable (numerics unchanged, just slower)
torch.backends.cudnn.enabled = False

FLIP_IDX = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 26, 25, 24, 23, 22,
            21, 20, 19, 18, 17, 27, 28, 29, 30, 35, 34, 33, 32, 31, 45, 44, 43, 42, 47, 46,
            39, 38, 37, 36, 41, 40, 54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55, 64, 63,
            62, 61, 60, 67, 66, 65]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nclasses", type=int, default=8, choices=[5, 8])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = dataset_path("affectnet").as_posix()  # has test_fullpath.pkl + test/<key>
    size = 256
    va = {"CCC": CCC, "PCC": PCC, "RMSE": RMSE, "SAGR": SAGR}
    expr = {"ACC": ACC}

    to_tensor = transforms.Compose([transforms.ToTensor()])
    aug = DataAugmentor(size, size)
    aug_flip = DataAugmentor(size, size, mirror=True, shape_mirror_indx=FLIP_IDX, flipping_probability=1.0)

    common = dict(root_path=root, subset="test", n_expression=args.nclasses, transform_image=to_tensor)
    ds = AffectNet(transform_image_shape=aug, **common)
    ds_flip = AffectNet(transform_image_shape=aug_flip, **common)

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=8)
    dl_flip = DataLoader(ds_flip, batch_size=args.batch_size, shuffle=False, num_workers=8)

    weights = REPO / "external" / "emonet" / "pretrained" / f"emonet_{args.nclasses}.pth"
    state = torch.load(str(weights), map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in state.items()}
    net = EmoNet(n_expression=args.nclasses).to(args.device)
    net.load_state_dict(state, strict=False)
    net.eval()

    print(f"EmoNet {args.nclasses}-class on AffectNet cleaned test ({len(ds)} imgs), flip-averaged:")
    evaluate_flip(net, dl, dl_flip, device=args.device,
                  metrics_valence_arousal=va, metrics_expression=expr)


if __name__ == "__main__":
    main()
