"""Join the released, opaque-keyed predictions to YOUR licensed copy of the datasets.

The release contains no file names, subject IDs or labels. This script recomputes the keys
from your local files (sha256 of each image / source video, see src/childaffect/keys.py),
reports how many released rows it can match, and optionally rebuilds the per-sample JSONL
files (with your local paths, labels and metadata) that the analysis scripts read.

    # 1. point the harness at your data (or edit config.yaml)
    export CHILDAFFECT_DATA_ROOT=/path/to/datasets
    # LIRIS-CSE / EmoReact: extract the frames first (scripts/extract_frames.py, find_apex.py)
    export CHILDAFFECT_LIRIS_FRAMES_SUBDIR=frames_late   # window 0.75-0.98, see README
    # 2. match rate only
    python scripts/join_local.py --datasets cafe rafd
    # 3. rebuild <output_root>/predictions/*.jsonl for the analysis scripts
    python scripts/join_local.py --write-jsonl
    # 4. rebuild every participant split of the paper (membership is not released)
    python scripts/join_local.py --splits

Hashing reads every file once; pass --hash-cache to memoise across runs. Nothing is sent
anywhere; everything stays on your machine.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True   # keep the release tree free of __pycache__/

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip
import json
import os  # noqa: E402
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from childaffect import keys as K  # noqa: E402
from childaffect.paths import output_root  # noqa: E402

OPENFACE_AUS = [1, 2, 4, 6, 9, 12, 25, 26]


def read_pred(path: Path):
    with gzip.open(path, "rt", newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def _num(v, cast=float):
    return None if v in ("", None) else cast(v)


def jsonl_record(model, ds, s, row):
    """Rebuild the harness' internal per-sample record (scripts/eval_model.py format)."""
    no_face = row["no_face"] == "1"
    logits = [_num(row[f"logit_{i}"]) for i in range(8)]
    extras = {}
    if model.startswith("libreface"):
        extras["au_intensity"] = {c: _num(v) for c, v in row.items()
                                  if c.startswith("au_") and c.endswith("_intensity")}
    elif model.startswith("openface3"):
        extras["au"] = [_num(row.get(f"au_{n}")) for n in OPENFACE_AUS]
    rec = {
        "path": s.path, "true_label": s.label, "true_raw": s.raw_label,
        "pred_label": _num(row["pred_label"], int),
        "logits8": None if no_face else logits,
        "valence_pred": _num(row.get("valence_pred")),
        "arousal_pred": _num(row.get("arousal_pred")),
        "valence_true": s.valence, "meta": s.meta, "extras": extras, "no_face": no_face,
        "model": model,
    }
    rec["set" if ds == "affectnet_val" else "dataset"] = ds
    return rec


def write_splits(split_inputs):
    """Rebuild the paper's participant splits (childaffect.keys.paper_splits) from the local
    native IDs and write them as subject_key lists. Never publish these files: membership
    follows native-ID order."""
    if not split_inputs:
        print("--splits: none of cafe/childefes/nimh_chefs/rafd could be loaded")
        return
    defs = K.paper_splits({d: s for d, (s, _) in split_inputs.items()})
    sd = output_root() / "splits"
    sd.mkdir(parents=True, exist_ok=True)

    def conv(o, skeys):
        if isinstance(o, dict):
            return {k: conv(v, skeys) for k, v in o.items()}
        return sorted(skeys[i] for i in o)

    for d, sp in defs.items():
        skeys = split_inputs[d][1]
        out = {"dataset": d, "unit": "subject_key (local only, do not publish)",
               **conv(sp, skeys)}
        (sd / f"{d}.json").write_text(json.dumps(out, indent=1) + "\n")
        det = out["deterministic"]
        n_sch = sum(len(v) for k, v in out.items() if k in ("stage_a_robust", "adult_probe"))
        print(f"  splits {d}: deterministic {len(det['train'])}/{len(det['test'])} train/test, "
              f"+{n_sch} seeded splits -> {sd / f'{d}.json'}")


SHARED_CROP_MODELS = ["emonet8", "emotiefflib", "ddamfn", "openface3"]


def write_affectnet_draws(rel, split_inputs, hasher):
    """Rebuild the AffectNet images drawn by the adult arm of scripts/adult_probe.py (seeds
    1-9, per model) as sample_key lists. Needs CAFE and AffectNet locally. The draw depends on
    which AffectNet images each model could encode (its frozen-feature cache): for the four
    shared-crop models these are all train images and the val images not marked no_face in
    the released predictions; for LibreFace, the images with a MediaPipe crop in your
    <cache_root>/libreface_aligned (exists only after you ran LibreFace's feature extraction)."""
    import hashlib
    from childaffect.paths import shared_cache_dir
    if "cafe" not in split_inputs:
        print("AffectNet draws: need CAFE locally, skipped")
        return
    try:
        an_train = K.affectnet_train_sample()
        val = K.load_samples("affectnet_val")
    except Exception as e:
        print(f"AffectNet draws: cannot load AffectNet locally ({e}), skipped")
        return
    an_val = [(s.path, s.label) for s in val]
    cafe = split_inputs["cafe"][0]
    val_key = {}
    lists = {}
    for m in SHARED_CROP_MODELS:
        f = rel / "predictions" / f"{m}_affectnet_val.csv.gz"
        _, rows = read_pred(f)
        noface = {r["sample_key"] for r in rows if r["no_face"] == "1"}
        if noface and not val_key:
            val_key = {p: hasher.sample_key(p) for p, _ in an_val}
        lists[m] = (an_train, [(p, y) for p, y in an_val if val_key.get(p) not in noface])
    crops = shared_cache_dir() / "libreface_aligned"
    if crops.exists():
        have = {f[:-4] for f in os.listdir(crops) if f.endswith(".png")}
        key = lambda p: hashlib.sha1(os.path.abspath(p).encode()).hexdigest()  # noqa: E731
        lists["libreface"] = ([t for t in an_train if key(t[0]) in have],
                              [t for t in an_val if key(t[0]) in have])
    else:
        print("AffectNet draws: no LibreFace crop cache, LibreFace draws skipped")
    out = {"dataset": "affectnet", "unit": "sample_key (local only, do not publish)",
           "adult_probe": {}}
    for m, (tr, va) in lists.items():
        d = K.adult_probe_draws(cafe, tr, va)
        out["adult_probe"][m] = {f"seed_{k}": {part: sorted(hasher.sample_key(p) for p in v[part])
                                                for part in ("train", "test")}
                                 for k, v in d.items()}
        print(f"  AffectNet draws {m}: seeds 1-9 rebuilt")
    hasher.save()
    sd = output_root() / "splits"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "affectnet_adult_probe.json").write_text(json.dumps(out) + "\n")
    print(f"  -> {sd / 'affectnet_adult_probe.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=str(REPO), help="release root (has predictions/)")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--hash-cache", default=None, help="JSON file to memoise file hashes")
    ap.add_argument("--write-jsonl", action="store_true",
                    help="write <output_root>/predictions/*.jsonl for the analysis scripts")
    ap.add_argument("--splits", action="store_true",
                    help="rebuild every participant split used in the paper (deterministic, "
                         "stage_a_robust seeds 0-9, adult_probe seeds 1-9) and the adult_probe "
                         "AffectNet draws from your local copies; writes <output_root>/splits/")
    args = ap.parse_args()
    os.environ.setdefault("CHILDAFFECT_LIRIS_FRAMES_SUBDIR", "frames_late")

    rel = Path(args.release)
    files = sorted((rel / "predictions").glob("*.csv.gz"))
    by_ds = defaultdict(list)
    for f in files:
        ds = next(d for d in K.LOADERS if f.name.endswith(f"_{d}.csv.gz"))
        by_ds[ds].append(f)
    todo = args.datasets or sorted(by_ds)
    hasher = K.HashCache(args.hash_cache)
    outdir = output_root() / "predictions"
    summary, split_inputs = {}, {}

    for ds in todo:
        try:
            samples = K.load_samples(ds)
        except Exception as e:                      # dataset absent / not extracted
            print(f"[{ds}] cannot load local copy: {e}")
            continue
        per_path, skeys, missing = K.key_samples(ds, samples, hasher)
        local = {}
        for s in samples:
            if s.path in per_path:
                k, frame, subj = per_path[s.path]
                local.setdefault((k, frame), []).append((s, subj))
        local_subj = set(skeys.values())
        print(f"[{ds}] local: {len(samples)} samples, {len(per_path)} keyed, "
              f"{len(missing)} without source file, {len(skeys)} participants")
        for f in by_ds.get(ds, []):
            header, rows = read_pred(f)
            hit = sum((r["sample_key"], r["frame_idx"]) in local for r in rows)
            subj_ok = sum(1 for r in rows if r["subject_key"] and r["subject_key"] in local_subj)
            subj_n = sum(1 for r in rows if r["subject_key"])
            model = rows[0]["model"] if rows else f.name.split(f"_{ds}")[0]
            print(f"  {f.name}: matched {hit}/{len(rows)} rows ({hit / max(1, len(rows)):.1%})"
                  + (f", subject_key {subj_ok}/{subj_n}" if subj_n else ""))
            summary[f.name] = dict(rows=len(rows), matched=hit, subject_rows=subj_n,
                                   subject_matched=subj_ok)
            if args.write_jsonl:
                outdir.mkdir(parents=True, exist_ok=True)
                name = (f"anval_{model}_raw.jsonl" if ds == "affectnet_val"
                        else f"{model}_{ds}.jsonl")
                # Duplicate keys (byte-identical files, e.g. 9 groups in AffectNet-val) can carry
                # different released outputs (the crop also depends on per-file annotations).
                # Keep every released row: the n-th local file of a key group (loader order)
                # gets the n-th released row of that key (release order, sorted by content);
                # with more local files than rows the rows are reused cyclically. Aggregates
                # are reproduced exactly; the pairing within a group is arbitrary.
                want = defaultdict(list)
                for r in rows:
                    want[(r["sample_key"], r["frame_idx"])].append(r)
                used = defaultdict(int)
                with open(outdir / name, "w") as fo:
                    for s in samples:                     # loader order
                        if s.path not in per_path:
                            continue
                        k, frame, _ = per_path[s.path]
                        grp = want.get((k, frame))
                        if not grp:
                            continue
                        r = grp[used[(k, frame)] % len(grp)]
                        used[(k, frame)] += 1
                        fo.write(json.dumps(jsonl_record(model, ds, s, r)) + "\n")
                print(f"    wrote {outdir / name}")
        if ds in K.SPLIT_DATASETS:
            split_inputs[ds] = (samples, skeys)
    hasher.save()
    if args.splits:
        write_splits(split_inputs)
        write_affectnet_draws(rel, split_inputs, hasher)
    tot = sum(v["rows"] for v in summary.values())
    hit = sum(v["matched"] for v in summary.values())
    if tot:
        print(f"overall: matched {hit}/{tot} released rows ({hit / tot:.1%})")


if __name__ == "__main__":
    main()
