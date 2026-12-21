"""Data-driven apex selection for spontaneous-expression video (LIRIS first).

Trajectory is neutral → onset → APEX (held plateau) → offset → neutral. The apex is
where the face is maximally DEFORMED from neutral but momentarily STILL (low velocity);
the onset/offset motion is noise. So velocity-peak is wrong — we want the high-deformation
low-velocity plateau.

Pipeline per clip:
  1. dense-sample N frames across the whole clip; FAN-68 landmarks each (cached).
  2. deformation d(t) = Procrustes disparity (scale+rotation+translation removed → pure
     shape change, NOT head movement) between each frame and a NEUTRAL reference.
  3. neutral ref = Procrustes-mean of the lowest-deformation frames (neutral dominates the
     start+end, so the low-d cluster is neutral — no assume-frame-0 needed).
  4. apex = peak of smoothed d(t) (plateau centre, low velocity by construction); take the
     `--pick` frames around it.
  5. write those frames to the `frames_apex` cache subdir.

Eval on them:  CHILDAFFECT_LIRIS_FRAMES_SUBDIR=frames_apex python scripts/eval_model.py \
                 --model <m> --dataset liris_cse

Run:  python scripts/find_apex.py --dataset liris_cse [--dense 30] [--pick 3]
Model-agnostic (FAN geometry only — no emotion model sees it), so fair to eval all 5.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch

torch.backends.cudnn.enabled = False  # cu130 wheel cuDNN sublibrary mismatch (FAN/SFD)

from childaffect.paths import dataset_cache_dir, dataset_path

# reuse extract_frames' per-dataset video location
sys.path.insert(0, str(REPO / "scripts"))
from extract_frames import CFG, frame_indices  # noqa: E402


def get_fan(device):
    import face_alignment
    return face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,
                                        device=device, flip_input=False)


def procrustes_disparity(ref, x):
    """scipy Procrustes disparity (M^2) after optimal translation+scale+rotation."""
    from scipy.spatial import procrustes
    try:
        _, _, d = procrustes(ref, x)
        return float(d)
    except Exception:
        return np.nan


def procrustes_align_to(ref, x):
    """Return x aligned onto ref (standardized) — for averaging shapes."""
    from scipy.spatial import procrustes
    _, x2, _ = procrustes(ref, x)
    return x2


def dense_landmarks(video, n, fan, cache_dir, det_max_side=720):
    """N dense (idx,pct,landmarks68) across the whole clip; cached per clip."""
    import cv2
    cp = cache_dir / f"{video.stem}.json"
    if cp.exists():
        d = json.loads(cp.read_text())
        return [(e["idx"], e["pct"], np.array(e["lm"], np.float32) if e["lm"] else None)
                for e in d]
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = frame_indices(total, 0.0, 1.0, n)   # whole clip
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sc = det_max_side / max(h, w) if max(h, w) > det_max_side else 1.0
        small = cv2.resize(rgb, (int(w * sc), int(h * sc))) if sc != 1.0 else rgb
        preds = fan.get_landmarks(small)
        lm = None if not preds else (np.array(preds[0], np.float32) / sc)
        pct = int(round(100 * idx / max(total - 1, 1)))
        out.append((int(idx), pct, lm))
    cap.release()
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps([{"idx": i, "pct": p, "lm": (l.tolist() if l is not None else None)}
                              for i, p, l in out]))
    return out


def neutral_reference(shapes):
    """Procrustes-mean of the lowest-deformation third of frames (the neutral cluster)."""
    mean0 = shapes[0]
    for _ in range(3):                                  # quick generalized-Procrustes mean
        aligned = np.stack([procrustes_align_to(mean0, s) for s in shapes])
        mean0 = aligned.mean(0)
    d0 = np.array([procrustes_disparity(mean0, s) for s in shapes])
    low = np.argsort(d0)[:max(2, len(shapes) // 3)]     # lowest-deformation third = neutral
    ref = shapes[low[0]]
    for _ in range(3):
        ref = np.stack([procrustes_align_to(ref, shapes[i]) for i in low]).mean(0)
    return ref


def pick_apex(deform, pick):
    """Smooth d(t), return indices of the `pick` frames around the deformation peak."""
    d = np.array(deform, float)
    k = min(5, len(d) // 4 * 2 + 1) or 1                # odd smoothing window
    pad = k // 2
    sm = np.convolve(np.pad(d, pad, mode="edge"), np.ones(k) / k, "valid")
    peak = int(np.argmax(sm))
    lo = max(0, peak - pick // 2)
    return list(range(lo, min(len(d), lo + pick)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="liris_cse")
    ap.add_argument("--dense", type=int, default=30)
    ap.add_argument("--pick", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import cv2
    cfg = CFG[args.dataset]
    vids = []
    base = dataset_path(args.dataset) / cfg["subdir"]
    for g in cfg["globs"]:
        vids += sorted(base.rglob(g))
    print(f"{args.dataset}: {len(vids)} clips, dense={args.dense}, pick={args.pick}")

    fan = get_fan(args.device)
    lm_cache = dataset_cache_dir(args.dataset, "landmarks_dense")
    out_root = dataset_cache_dir(args.dataset, "frames_apex")
    n_ok = 0
    for vi, v in enumerate(vids):
        dense = dense_landmarks(v, args.dense, fan, lm_cache)
        valid = [(i, p, lm) for i, p, lm in dense if lm is not None]
        if len(valid) < 4:
            continue
        shapes = [lm for _, _, lm in valid]
        ref = neutral_reference(shapes)
        deform = [procrustes_disparity(ref, s) for s in shapes]
        sel = pick_apex(deform, args.pick)
        # write selected frames
        out_dir = out_root / v.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(v))
        for j in sel:
            idx, pct, _ = valid[j]
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(str(out_dir / f"f{idx}_{pct}.jpg"), frame)
        cap.release()
        n_ok += 1
        if (vi + 1) % 50 == 0:
            print(f"  {vi+1}/{len(vids)} clips")
    print(f"done: apex frames for {n_ok} clips → {out_root}")


if __name__ == "__main__":
    main()
