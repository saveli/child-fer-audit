"""Measured skin tone (ITA) on CAFE.

Race labels are only a coarse proxy for skin tone (Black and White children score about
equally, 0.60 vs 0.61). This measures tone directly instead of relying on the race
labels. Needs the CAFE images and the cached FAN-68 landmarks; CPU-only. The per-child
output stays local: only aggregate bands/correlations are released.

Individual Typology Angle is the standard objective tone measure:

    ITA = arctan((L* - 50) / b*) * 180/pi        (CIELAB, D65)

Higher ITA = lighter. Conventional bands: very light >55, light 41-55, intermediate 28-41,
tan 10-28, brown -30-10, dark < -30.

Method. Two cheek patches per face (cheeks, not forehead: children's foreheads are commonly
hair-occluded), located from FAN-68 landmarks and sized relative to interocular distance, so
patch size tracks face scale. Within each patch we trim the darkest and brightest pixels
before taking the median, which removes cast shadow and specular highlight, the two things
that most corrupt naive ITA. Per image we take the median over both patches; per child we
take the median over their images.

Outputs:
  1. ITA distribution per CAFE race label - tests the paper's own unmeasured premise that
     Black and White sit near the extremes, and where South Asian actually falls.
  2. Per-child accuracy vs per-child ITA, Spearman, pooled and per model.
  3. Accuracy by ITA band, so a non-monotone tone effect cannot hide inside a linear null.

Reading it: a null here is worth far more than the published null, because it is a null on a
measured continuous variable rather than on a 3-level label. If ITA does predict accuracy,
better that we find it than a reader.

CPU-only.
  PYTHONPATH=src:scripts python scripts/skin_tone_ita.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from childaffect.paths import output_root  # noqa: E402

import numpy as np
from scipy import stats

MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]
TRIM = 0.20          # drop this fraction at each luminance tail inside a patch
LOCAL_NOTE = ("this local rerun contains unsuppressed small cells: keep it local, do not "
              "share or publish it (README section 4.3 lists the release suppression)")
PATCH_FRAC = 0.16    # patch half-size as a fraction of interocular distance
BANDS = [(-1e9, -30, "dark"), (-30, 10, "brown"), (10, 28, "tan"),
         (28, 41, "intermediate"), (41, 55, "light"), (55, 1e9, "very light")]


def cheek_centers(lm):
    """Two cheek patch centres from FAN-68 landmarks, plus a scale.

    FAN-68: 0-16 jaw, 27-35 nose, 36-41 right eye, 42-47 left eye. A point midway between a
    lateral jaw landmark and the nose ala lands on the mid-cheek, clear of eye, mouth and
    jaw edge.
    """
    right = (lm[3] + lm[31]) / 2.0
    left = (lm[13] + lm[35]) / 2.0
    eye_r, eye_l = lm[36:42].mean(0), lm[42:48].mean(0)
    inter = float(np.linalg.norm(eye_l - eye_r))
    return [right, left], inter


def patch_median_rgb(img, centre, half):
    h, w = img.shape[:2]
    x, y = int(round(centre[0])), int(round(centre[1]))
    r = max(2, int(round(half)))
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    px = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    if len(px) < 9:
        return None
    lum = px @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = np.quantile(lum, TRIM), np.quantile(lum, 1 - TRIM)
    keep = px[(lum >= lo) & (lum <= hi)]
    if len(keep) < 4:
        keep = px
    return np.median(keep, axis=0)


def ita_from_rgb(rgb):
    from skimage.color import rgb2lab
    lab = rgb2lab((np.asarray(rgb, np.float64) / 255.0).reshape(1, 1, 3)).ravel()
    L, b = float(lab[0]), float(lab[2])
    if abs(b) < 1e-6:
        return None
    return float(np.degrees(np.arctan((L - 50.0) / b)))


def band_of(ita):
    for lo, hi, name in BANDS:
        if lo <= ita < hi:
            return name
    return "unknown"


def main():
    from childaffect.paths import dataset_cache_dir
    from childaffect.eval.runner import _load_rgb
    from eval_model import load_samples

    lm_dir = dataset_cache_dir("cafe", "landmarks_fan")
    samples = [s for s in load_samples("cafe") if s.label is not None]
    print(f"CAFE labelled samples: {len(samples)}")

    per_img = {}
    skipped = {"no_landmarks": 0, "no_patch": 0, "no_ita": 0}
    for i, s in enumerate(samples):
        cp = lm_dir / f"{Path(s.path).name}.json"
        if not cp.exists():
            skipped["no_landmarks"] += 1
            continue
        d = json.loads(cp.read_text())
        if d is None:
            skipped["no_landmarks"] += 1
            continue
        lm = np.array(d, np.float32)
        img = _load_rgb(s.path)
        centres, inter = cheek_centers(lm)
        half = max(3.0, PATCH_FRAC * inter)
        vals = [patch_median_rgb(img, c, half) for c in centres]
        vals = [v for v in vals if v is not None]
        if not vals:
            skipped["no_patch"] += 1
            continue
        itas = [ita_from_rgb(v) for v in vals]
        itas = [v for v in itas if v is not None]
        if not itas:
            skipped["no_ita"] += 1
            continue
        per_img[s.path] = dict(ita=float(np.median(itas)), subject=s.subject)
        if (i + 1) % 300 == 0:
            print(f"  {i+1}/{len(samples)} images")
    print(f"measured {len(per_img)} images | skipped {skipped}\n")

    # --- per-model correctness, joined on path ---
    correct = {m: {} for m in MODELS}
    meta = {}
    for m in MODELS:
        for line in (output_root() / "predictions" / f"{m}_cafe.jsonl").open():
            r = json.loads(line)
            if r["no_face"] or r["true_label"] is None:
                continue
            correct[m][r["path"]] = int(r["true_label"] == r["pred_label"])
            meta.setdefault(r["path"], r["meta"])

    paths = [p for p in per_img if all(p in correct[m] for m in MODELS)]
    print(f"images with ITA and all 5 models scored: {len(paths)}\n")

    # --- per child ---
    by_sub = {}
    for p in paths:
        s = per_img[p]["subject"]
        e = by_sub.setdefault(s, dict(ita=[], acc={m: [] for m in MODELS},
                                      race=str((meta[p] or {}).get("race"))))
        e["ita"].append(per_img[p]["ita"])
        for m in MODELS:
            e["acc"][m].append(correct[m][p])
    for s, e in by_sub.items():
        e["ita"] = float(np.median(e["ita"]))
        e["acc_pooled"] = float(np.mean([np.mean(e["acc"][m]) for m in MODELS]))
        for m in MODELS:
            e["acc"][m] = float(np.mean(e["acc"][m]))
    print(f"children with ITA: {len(by_sub)}\n")

    # --- 1. ITA by race label ---
    print("=== measured ITA by CAFE race label (per child) ===")
    print(f"{'race':<28}{'n':>4}{'median ITA':>12}{'IQR':>18}{'band(median)':>15}")
    races = {}
    for s, e in by_sub.items():
        races.setdefault(e["race"], []).append(e["ita"])
    race_rows = {}
    for r, v in sorted(races.items(), key=lambda kv: -np.median(kv[1])):
        v = np.array(v)
        q1, q3 = np.percentile(v, [25, 75])
        race_rows[r] = dict(n=len(v), median=float(np.median(v)),
                            q1=float(q1), q3=float(q3), band=band_of(float(np.median(v))))
        print(f"{r:<28}{len(v):>4}{np.median(v):>12.1f}{f'[{q1:.1f}, {q3:.1f}]':>18}"
              f"{band_of(float(np.median(v))):>15}")

    # --- 2. ITA vs accuracy ---
    ita = np.array([by_sub[s]["ita"] for s in by_sub])
    print("\n=== per-child ITA vs per-child accuracy (Spearman over children) ===")
    corr = {}
    accp = np.array([by_sub[s]["acc_pooled"] for s in by_sub])
    rho, p = stats.spearmanr(ita, accp)
    corr["pooled"] = dict(rho=float(rho), p=float(p), n=len(ita))
    print(f"  {'pooled 5 models':<18} rho={rho:+.3f}  p={p:.3f}  n={len(ita)}")
    for m in MODELS:
        a = np.array([by_sub[s]["acc"][m] for s in by_sub])
        rho, p = stats.spearmanr(ita, a)
        corr[m] = dict(rho=float(rho), p=float(p), n=len(ita))
        print(f"  {m:<18} rho={rho:+.3f}  p={p:.3f}")

    # --- 3. accuracy by ITA band (catches non-monotone effects a rho would miss) ---
    print("\n=== pooled accuracy by ITA band (per child) ===")
    print(f"{'band':<16}{'n':>4}{'acc':>8}{'95% CI':>18}")
    bands = {}
    for s, e in by_sub.items():
        bands.setdefault(band_of(e["ita"]), []).append(e["acc_pooled"])
    band_rows = {}
    order = [n for _, _, n in BANDS]
    rng = np.random.default_rng(0)
    for b in order:
        if b not in bands:
            continue
        v = np.array(bands[b])
        boot = [float(rng.choice(v, size=len(v), replace=True).mean()) for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        band_rows[b] = dict(n=len(v), acc=float(v.mean()), lo=float(lo), hi=float(hi))
        print(f"{b:<16}{len(v):>4}{v.mean():>8.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}")

    # local rerun: per-child ITA and unsuppressed bands, never the released file
    out = output_root() / "results" / "skin_tone_ita_local.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        n_images=len(paths), n_children=len(by_sub), skipped=skipped,
        params=dict(trim=TRIM, patch_frac=PATCH_FRAC),
        race=race_rows, correlations=corr, bands=band_rows,
        per_child={s: dict(ita=e["ita"], race=e["race"], acc_pooled=e["acc_pooled"])
                   for s, e in by_sub.items()}), indent=1))
    print(f"\nwrote {out}\n  per-child values; " + LOCAL_NOTE)


if __name__ == "__main__":
    main()
