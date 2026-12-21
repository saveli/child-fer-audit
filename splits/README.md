# Participant splits: definitions only

No list of participants is published for any child dataset, for any split: every split is a
deterministic function of the sorted native participant IDs (and, for the seeded ones, a public
seed), so publishing membership would reveal the native-ID order of the children. Rebuild the
splits from your own licensed copy:

```bash
python scripts/join_local.py --splits     # writes <output_root>/splits/<dataset>.json locally
```

Implementation: `src/childaffect/keys.py::paper_splits`, verified at build time to reproduce
the research code split by split.

Participants are the dataset loaders' `subject_id`s of the labelled samples (as cached in the
frozen-feature files). Every split is participant-disjoint; the test fraction is 30%
(`max(1, int(0.3 * n))` participants), all others are train.

| dataset | participants | images in feature cache | test participants (30%) | train participants |
|---|---:|---:|---:|---:|
| cafe | 154 | 1192 | 46 | 108 |
| childefes | 34 | 158 | 10 | 24 |
| nimh_chefs | 59 | 533 | 17 | 42 |
| rafd | 10 | 80 | 3 | 7 |

| split | datasets | definition | used for |
|---|---|---|---|
| `deterministic` | cafe, childefes, nimh_chefs, rafd | sort native IDs as strings, last 30% = test | `tab:probe` (seed 0), `tab:fix`, `linear_probe.py`, `improve_ab.py` |
| `stage_a_robust/seed_0..9` | cafe, childefes, nimh_chefs, rafd | `np.random.RandomState(seed)`, one stream per seed shared across the four datasets in this order; `shuffle(sorted IDs)`, first 30% = test | multi-seed refit (`stage_a_robust.py`) |
| `adult_probe/seed_1..9` | cafe | `np.random.default_rng(seed).choice(sorted IDs, n_test, replace=False)` | supplementary probe (`adult_probe.py`; seed 0 = deterministic) |

## AffectNet draws of the adult probe

`adult_probe.py` (seeds 1-9) also draws AffectNet images, class-matched to each seed's CAFE
train/test split: train from the class-balanced AffectNet manual-train sample
(`keys.affectnet_train_sample`, up to 6000 per class, `default_rng(0)`), test from the
AffectNet validation set, restricted to CAFE's 7 classes. The draw depends on which images a
model could encode (all train images and all val images except the released `no_face` rows
for the four shared-crop models; images with a MediaPipe crop for LibreFace). These lists are
not published (each reveals a CAFE test set's class histogram). Rebuild them with the same
command, which needs CAFE and AffectNet locally (plus LibreFace's crop cache for LibreFace):

```bash
python scripts/join_local.py --splits     # also writes <output_root>/splits/affectnet_adult_probe.json
```
