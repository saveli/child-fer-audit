"""Extract apex/representative frames from video datasets → shared mount cache.

Frames cached at  <data_root>/<DatasetDir>/.childaffect/frames/<clipstem>/f{idx}_{pct}.jpg
so every user shares them. Strategy per dataset:
  - liris_cse: clips pre-segmented, apex near MIDDLE (slight shift to end) → sample 0.40-0.70.
  - emoreact: multi-label presence ("emotion appears >=once") → sample WHOLE clip 0.10-0.90, n=7.

Run:  python scripts/extract_frames.py --dataset liris_cse [--n 3]
"""

import argparse
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from childaffect.paths import dataset_cache_dir, dataset_path  # noqa: E402

CFG = {
    "liris_cse": dict(subdir="LIRISChildrenSpontaneousFacialExpressionVideoDatabase/videos_208",
                      globs=("*.mp4", "*.avi"), lo=0.40, hi=0.70, n=3),
    "emoreact": dict(subdir="EmoReact_V_1.0/EmoReact_V_1.0/Data",
                     globs=("*.mp4",), lo=0.10, hi=0.90, n=7),
}


def frame_indices(total, lo, hi, n):
    if total <= 0:
        return []
    a, b = int(lo * total), int(hi * total)
    b = min(b, total - 1)
    if n == 1:
        return [b]
    step = (b - a) / (n - 1) if n > 1 else 0
    return sorted({min(total - 1, int(a + i * step)) for i in range(n)})


def extract_one(video: Path, out_dir: Path, lo, hi, n):
    saved = [p for p in out_dir.glob("f*.jpg")] if out_dir.exists() else []
    if saved:
        return saved  # cached
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = frame_indices(total, lo, hi, n)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        pct = int(round(100 * idx / max(total - 1, 1)))
        p = out_dir / f"f{idx}_{pct}.jpg"
        cv2.imwrite(str(p), frame)
        out.append(p)
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CFG))
    ap.add_argument("--n", type=int)
    ap.add_argument("--lo", type=float, help="window start (fraction of clip); default per dataset")
    ap.add_argument("--hi", type=float, help="window end (fraction of clip); default per dataset")
    ap.add_argument("--subdir", default="frames", help="cache subdir to write frames to")
    args = ap.parse_args()
    cfg = dict(CFG[args.dataset])
    n = args.n or cfg["n"]
    cfg["lo"] = cfg["lo"] if args.lo is None else args.lo
    cfg["hi"] = cfg["hi"] if args.hi is None else args.hi

    src = dataset_path(args.dataset) / cfg["subdir"]
    vids = sorted(p for g in cfg["globs"] for p in src.rglob(g))
    frames_root = dataset_cache_dir(args.dataset, args.subdir)
    print(f"{args.dataset}: {len(vids)} clips → {n} frames each [{cfg['lo']:.0%}-{cfg['hi']:.0%}]")

    total_frames = 0
    for i, v in enumerate(vids):
        out = extract_one(v, frames_root / v.stem, cfg["lo"], cfg["hi"], n)
        total_frames += len(out)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(vids)} clips, {total_frames} frames")
    print(f"done: {total_frames} frames in {frames_root}")


if __name__ == "__main__":
    main()
