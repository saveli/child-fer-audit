# child-fer-audit

Code and data release for

> Tobias Hallmen, Robin-Nico Kampa, Elisabeth André.
> **Whose Face Is It Anyway? A Multi-Model Audit of Facial Affect Recognition on Children, and
> Why the Gap Is the Head, Not the Features.** WACV 2027. [arXiv:2610.08279](https://arxiv.org/abs/2610.08279)

This repository releases the **audit, not the data**: the evaluation pipeline, per-sample model
outputs under opaque keys, participant-level keys, the participant-level split definitions,
aggregate statistics and the analysis code. It contains no images, no ground-truth label
columns, no demographic metadata and no native file names or participant IDs of any dataset.

**Participant-level split IDs.** The paper promises participant-level split IDs. The
predictions files of the child datasets carry a participant-level key (`subject_key`) on every
row (for EmoReact, which ships no participant IDs, the key identifies a clip, not a verified
child; it is empty for AffectNet and ABAW, where no identities are used). The exact
participant-level splits are **not published as membership lists**; licensees rebuild them
locally with `python scripts/join_local.py --splits` (section 4.2). Publishing split membership
would reveal the native-ID order of the participants (every split, including the seeded ones,
is a deterministic function of the sorted native IDs and a public seed), and native IDs of
several datasets encode the children's sex and race.

## Correction relative to arXiv v1

arXiv v1 of the paper (2610.08279v1) predates the fix of a bug in the face-landmark cache
of the four models that use the shared FAN crop (EmoNet, EmotiEffLib, DDAMFN++, OpenFace
3.0): cached FAN landmarks and detections were keyed by the image **file name** only. Video
frames are extracted as `frames/<clip>/f{idx}_{pct}.jpg`, so frames of different clips with the same index collided
and one clip's landmarks were used to crop another clip's face (about 70% of the LIRIS-CSE and
88% of the EmoReact frames were affected). The cache is now keyed by the dataset-relative path
(`childaffect.paths.sample_cache_key`; regression test `tests/test_cache_keys.py`), all video
results of the four FAN models were recomputed, and the WACV 2027 paper reports the
corrected numbers (LIRIS-CSE clip accuracy 0.30-0.46, EmoReact macro AUC 0.55-0.61, EmoNet
per-clip child valence CCC 0.39). This release contains only the corrected video outputs.
Unaffected: all image datasets (unique file names), AffectNet (precomputed boxes), Aff-Wild2 /
ABAW (pre-aligned crops), LibreFace (own detector), and the probe and refit experiments, which
use image data only.

Contents

| path | what | license |
|---|---|---|
| `src/childaffect/` | pipeline: dataset loaders, label remaps, 5 model wrappers, eval runner, metrics, keys | MIT |
| `scripts/` | evaluation, probe/refit, fine-tune and statistics scripts; `join_local.py` | MIT |
| `scripts/setup/fetch_models.sh` | fetches third-party model code/weights at pinned versions | MIT (fetched content: own licenses) |
| `predictions/` | per-sample outputs, one file per (model, dataset) | CC BY-NC 4.0 |
| `splits/` | split definitions only (`README.md`); no membership lists | CC BY-NC 4.0 |
| `results/` | aggregate statistics behind the paper's tables and figures | CC BY-NC 4.0 |
| `MANIFEST.sha256` | sha256 of every other file in this release | |

## 1. Install

```bash
conda create -n childaffect python=3.13 && conda activate childaffect
pip install -e .              # CPU: loaders, keys, join_local, statistics
pip install -e ".[models]"    # + torch and the five model packages (GPU recommended)
bash scripts/setup/fetch_models.sh
cp config.example.yaml config.yaml   # then set data_root (or export CHILDAFFECT_DATA_ROOT)
```

Quick check without any data or GPU (CPU, under a minute):

```bash
sha256sum -c MANIFEST.sha256          # every released file is intact
pip install pytest && python -m pytest tests/   # cache-key regression test
python scripts/join_local.py --help
```

Versions in `pyproject.toml` are those used for the paper (except the `retina-face` pin, see its
comment; CPython 3.13, torch 2.12.0 with the CUDA 13.0 wheel). With that wheel the bundled cuDNN did not match our driver, so the eval
scripts set `torch.backends.cudnn.enabled = False`; this costs speed, not accuracy. Scripts that
import `scripts/eval_model.py` (most analysis scripts do, for the dataset registry) need torch;
the CPU wheel is enough for them.

All paths come from `config.yaml` or environment variables (`CHILDAFFECT_DATA_ROOT`,
`CHILDAFFECT_CACHE_ROOT`, `CHILDAFFECT_OUTPUT_ROOT`, model weight variables); see
`config.example.yaml` and `src/childaffect/paths.py`. Nothing is hard-coded.

## 2. Models

| key | model | upstream | version used | license |
|---|---|---|---|---|
| `emonet8` | EmoNet-8 (Toisoul et al. 2021) | github.com/face-analysis/emonet | commit `49eef30` | CC BY-NC-ND 4.0 (code and weights) |
| `emotiefflib` | EmotiEffLib EfficientNet-B0 (Savchenko) | pip `emotiefflib` | 1.1.1 | Apache-2.0 |
| `ddamfn` | DDAMFN++ AffectNet-8 (Zhang et al. 2023) | github.com/SainingZhang/DDAMFN | commit `cebfe5c` | none stated upstream (all rights reserved); fetch at your discretion |
| `openface3` | OpenFace 3.0 multitask (Hu et al. 2025) | pip `openface-test`, HF `nutPace/openface_weights` | 0.1.26, rev `3844412` | see the model card |
| `libreface` | LibreFace (Chang et al. 2024) | pip `libreface` | 0.2.0 | USC research-only |

`openface3_selfdet` (OpenFace 3.0 with its own bundled detector) and `libreface_fancrop`
(LibreFace fed the shared FAN crop) are the two preprocessing variants of Table `tab:preproc`.
No model code or weights are included here; `fetch_models.sh` clones/downloads them.

## 3. Data access

You need your own licensed copy of each dataset. Put them under `data_root` with these folder
names (keys in `src/childaffect/paths.py::DATASET_DIRS`):

| dataset | folder | how to obtain | used as |
|---|---|---|---|
| CAFE (LoBue & Thrasher 2015) | `CAFE/` | Databrary volume 30, https://databrary.org/volume/30 (authorized users) | 1192 images |
| NIMH-ChEFS (Egger et al. 2011) | `NIMH-ChEFS/` | from the authors / NIMH, see the paper (doi:10.1002/mpr.343) | 533 images (stray unlabelled `DSC_*.JPG` skipped) |
| ChildEFES (Negrão et al. 2021) | `ChildEFES/` | term of agreement with the authors, doi:10.3389/fpsyg.2021.666245 | 158 photos (videos unused) |
| RaFD, Kid subset (Langner et al. 2010) | `Radboud-Faces/` | https://rafd.socsci.ru.nl (conditions of use) | 80 images: 10 kids x 8 emotions, camera 090, frontal gaze |
| LIRIS-CSE (Khan et al. 2015; 2019) | `LIRIS-CSE/` | EULA, https://childrenfacialexpression.projet.liris.cnrs.fr | 190 clips, 3 frames each from the late window 0.75-0.98 |
| EmoReact (Nojavanasghari et al. 2016) | `EmoReact/` | from the authors (ICMI 2016 paper) | 1102 clips, 7 frames each |
| AffectNet (Mollahosseini et al. 2017) | `AffectNet/` | license agreement with the authors; see "AffectNet preparation" below | validation set (4000), train sample for probes |
| Aff-Wild2 / ABAW 5th (Kollias et al.) | `ABAW/5th/` | ABAW EULA via the challenge organisers | VA validation set, every 5th frame |

LIRIS-CSE: the paper uses one fixed late window for all models: 3 frames per clip between 0.75
and 0.98 of the clip (`extract_frames.py --lo 0.75 --hi 0.98 --subdir frames_late`, see below).
While indexing, the loader skips blended clips (two emotion words in the clip name) and yields
192 clips with 575 frames. Two of them are labelled `confusing`, which has no AffectNet-8
label (`labels.LIRIS_CSE` maps it to `None`): their 6 frames carry no label and are neither
scored nor released. That leaves 190 clips and 569 frames (one short clip yields 2), the 569
rows released per model.

#### AffectNet preparation

The AffectNet loader (`src/childaffect/datasets/affectnet.py`) reads
`<data_root>/AffectNet/val_fullpath.pkl`, the pickle format of EmoNet's AffectNet loader
(`external/emonet/emonet/data/affecnet.py`): a dict mapping `<folder>/<file>.jpg` (relative to
`Manually_Annotated_Images/`) to a dict with the fields of the official
`Manually_Annotated_file_lists/validation.csv` (`faceX, faceY, face_width, face_height,
landmarks, expression, valence, arousal`) plus `landmarks_fan` (68x2), `bbox_fan`
(`[x1, y1, x2, y2, score]` from FAN), `landmarks_fan_avg_score`, `expression_correct` and
`augmented`. We used the 4500-image pickle (4000 images with expression 0-7). It is not part of
the AffectNet distribution and we cannot redistribute it; build it from `validation.csv` and
FAN landmarks (`childaffect.eval.runner.get_fan`). The four shared-crop models crop from
`bbox_fan`, so boxes from another detector can change their AffectNet numbers slightly. The
training sample for the probes is read directly from `training.csv`
(`childaffect.keys.affectnet_train_sample`).

#### Dataset references

Please cite the dataset papers; several licenses require it (LIRIS-CSE: both Khan et al.
papers; ChildEFES: Negrão et al. 2021; Aff-Wild2: the ABAW papers). Images of LIRIS-CSE may
only be reproduced from its `allowed_images` folder with the notice "©LIRIS-CSE".

* CAFE: V. LoBue, C. Thrasher. The Child Affective Facial Expression (CAFE) set: validity and
  reliability from untrained adults. *Frontiers in Psychology* 5:1532, 2015.
  doi:10.3389/fpsyg.2014.01532
* NIMH-ChEFS: H. L. Egger, D. S. Pine, E. Nelson, E. Leibenluft, M. Ernst, K. E. Towbin,
  A. Angold. The NIMH Child Emotional Faces Picture Set (NIMH-ChEFS): a new set of children's
  facial emotion stimuli. *International Journal of Methods in Psychiatric Research*
  20(3):145-156, 2011. doi:10.1002/mpr.343
* ChildEFES: J. G. Negrão, A. A. C. Osorio, R. F. Siciliano, V. R. G. Lederman, E. H. Kozasa,
  M. E. F. D'Antino, A. Tamborim, V. Santos, D. L. B. de Leucas, P. S. Camargo, et al. The Child
  Emotion Facial Expression Set: a database for emotion recognition in children. *Frontiers in
  Psychology* 12:666245, 2021. doi:10.3389/fpsyg.2021.666245
* RaFD: O. Langner, R. Dotsch, G. Bijlstra, D. H. J. Wigboldus, S. T. Hawk, A. van Knippenberg.
  Presentation and validation of the Radboud Faces Database. *Cognition and Emotion*
  24(8):1377-1388, 2010. doi:10.1080/02699930903485076
* LIRIS-CSE: R. A. Khan, A. Meyer, S. Bouakaz. Automatic Affect Analysis: From Children to
  Adults. *Advances in Visual Computing (ISVC 2015)*, LNCS, pp. 304-313, Springer, 2015.
  doi:10.1007/978-3-319-27863-6_28
* LIRIS-CSE: R. A. Khan, A. Crenn, A. Meyer, S. Bouakaz. A novel database of children's
  spontaneous facial expressions (LIRIS-CSE). *Image and Vision Computing* 83-84:61-69, 2019.
  doi:10.1016/j.imavis.2019.02.004
* EmoReact: B. Nojavanasghari, T. Baltrušaitis, C. E. Hughes, L.-P. Morency. EmoReact: a
  multimodal approach and dataset for recognizing emotional responses in children. *Proc. 18th
  ACM International Conference on Multimodal Interaction (ICMI)*, pp. 137-144, 2016.
  doi:10.1145/2993148.2993168
* AffectNet: A. Mollahosseini, B. Hassani, M. H. Mahoor. AffectNet: a database for facial
  expression, valence, and arousal computing in the wild. *IEEE Transactions on Affective
  Computing* 10(1):18-31, 2019. doi:10.1109/TAFFC.2017.2740923
* Aff-Wild2 / ABAW: D. Kollias, P. Tzirakis, A. Baird, A. Cowen, S. Zafeiriou. ABAW:
  Valence-Arousal Estimation, Expression Recognition, Action Unit Detection & Emotional
  Reaction Intensity Estimation Challenges. *CVPR 2023 Workshops*, pp. 5889-5898, 2023.
  doi:10.1109/CVPRW59228.2023.00626
* Aff-Wild2: D. Kollias, S. Zafeiriou. Expression, Affect, Action Unit Recognition: Aff-Wild2,
  Multi-Task Learning and ArcFace. *British Machine Vision Conference (BMVC)*, 2019.
  arXiv:1910.04855. Also cite the further papers the ABAW organisers list in their access
  e-mail and on the current ABAW website.

Gotchas: NIMH-ChEFS contains one unlabelled camera file that the loader skips; RaFD is filtered
to the `Kid` models, frontal camera and gaze; for EmoReact only `EmoReact_V_1.0/EmoReact_V_1.0`
is read; LIRIS-CSE ships `.mp4` and `.avi`. Video datasets need frames first (needs OpenCV
from the `models` extra):

```bash
python scripts/extract_frames.py --dataset emoreact
python scripts/extract_frames.py --dataset liris_cse --lo 0.75 --hi 0.98 --subdir frames_late
export CHILDAFFECT_LIRIS_FRAMES_SUBDIR=frames_late   # the window used in the paper
```

(`scripts/find_apex.py` writes the data-driven apex frames of the negative result in Sec. 4 to
`frames_apex`.)

## 4. Released files

### 4.1 `predictions/{model}_{dataset}.csv.gz`

| file | rows | rows with subject_key |
|---|---:|---:|
| `predictions/ddamfn_affectnet_val.csv.gz` | 4000 | 0 |
| `predictions/ddamfn_cafe.csv.gz` | 1192 | 1192 |
| `predictions/ddamfn_childefes.csv.gz` | 158 | 158 |
| `predictions/ddamfn_emoreact.csv.gz` | 7714 | 7714 |
| `predictions/ddamfn_liris_cse.csv.gz` | 569 | 569 |
| `predictions/ddamfn_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/ddamfn_rafd.csv.gz` | 80 | 80 |
| `predictions/emonet8_abaw.csv.gz` | 75225 | 0 |
| `predictions/emonet8_affectnet_val.csv.gz` | 4000 | 0 |
| `predictions/emonet8_cafe.csv.gz` | 1192 | 1192 |
| `predictions/emonet8_childefes.csv.gz` | 158 | 158 |
| `predictions/emonet8_emoreact.csv.gz` | 7714 | 7714 |
| `predictions/emonet8_liris_cse.csv.gz` | 569 | 569 |
| `predictions/emonet8_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/emonet8_rafd.csv.gz` | 80 | 80 |
| `predictions/emotiefflib_abaw.csv.gz` | 75225 | 0 |
| `predictions/emotiefflib_affectnet_val.csv.gz` | 4000 | 0 |
| `predictions/emotiefflib_cafe.csv.gz` | 1192 | 1192 |
| `predictions/emotiefflib_childefes.csv.gz` | 158 | 158 |
| `predictions/emotiefflib_emoreact.csv.gz` | 7714 | 7714 |
| `predictions/emotiefflib_liris_cse.csv.gz` | 569 | 569 |
| `predictions/emotiefflib_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/emotiefflib_rafd.csv.gz` | 80 | 80 |
| `predictions/libreface_affectnet_val.csv.gz` | 4000 | 0 |
| `predictions/libreface_cafe.csv.gz` | 1192 | 1192 |
| `predictions/libreface_childefes.csv.gz` | 158 | 158 |
| `predictions/libreface_fancrop_cafe.csv.gz` | 1192 | 1192 |
| `predictions/libreface_fancrop_childefes.csv.gz` | 158 | 158 |
| `predictions/libreface_fancrop_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/libreface_fancrop_rafd.csv.gz` | 80 | 80 |
| `predictions/libreface_liris_cse.csv.gz` | 569 | 569 |
| `predictions/libreface_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/libreface_rafd.csv.gz` | 80 | 80 |
| `predictions/openface3_affectnet_val.csv.gz` | 4000 | 0 |
| `predictions/openface3_cafe.csv.gz` | 1192 | 1192 |
| `predictions/openface3_childefes.csv.gz` | 158 | 158 |
| `predictions/openface3_emoreact.csv.gz` | 7714 | 7714 |
| `predictions/openface3_liris_cse.csv.gz` | 569 | 569 |
| `predictions/openface3_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/openface3_rafd.csv.gz` | 80 | 80 |
| `predictions/openface3_selfdet_cafe.csv.gz` | 1192 | 1192 |
| `predictions/openface3_selfdet_childefes.csv.gz` | 158 | 158 |
| `predictions/openface3_selfdet_nimh_chefs.csv.gz` | 533 | 533 |
| `predictions/openface3_selfdet_rafd.csv.gz` | 80 | 80 |

Columns (nothing else is released):

| column | meaning |
|---|---|
| `dataset`, `model` | release names (`affectnet_val` = AffectNet validation set, `abaw` = Aff-Wild2 VA validation) |
| `sample_key` | `sha256(bytes of the source file)[:16]`, a pseudonymous content fingerprint (not invertible, but anyone holding a byte-identical copy of a file can link it to its rows). Image sets: the image. LIRIS-CSE, EmoReact, ABAW: the **source video** file |
| `frame_idx` | video datasets only: frame number within that video (LIRIS-CSE/EmoReact: 0-based decoder index `idx` of the extracted frame `f{idx}_{pct}.jpg`; ABAW: the 1-based frame number of the official aligned crop, suffixed `L`/`R` for the two-person videos released as left/right crops, so read it as a string: `pd.read_csv(f, dtype={"frame_idx": str})`). Empty for image sets |
| `subject_key` | `sha256(",".join(sorted(set(sample_keys of that participant))))[:12]`, participants as defined by the loaders (`subject_id`). Empty for AffectNet and ABAW (no participant identity used) |
| `no_face` | 1 if no face was found or the model returned nothing; such rows carry no prediction and are excluded from `n_scored` in the results JSON |
| `pred_label` | predicted class, AffectNet-8 index |
| `logit_0` ... `logit_7` | class scores in **AffectNet-8 order: 0 neutral, 1 happy, 2 sad, 3 surprise, 4 fear, 5 disgust, 6 anger, 7 contempt**, after remapping each model's native order. Raw head outputs (pre-softmax) for emonet8, emotiefflib, ddamfn, openface3(_selfdet). LibreFace: see below. Empty = class not emitted / no face |
| `valence_pred`, `arousal_pred` | only for models with a V/A head (emonet8, emotiefflib) |
| `au_1_intensity` ... `au_26_intensity` | LibreFace AU intensity outputs (libreface, libreface_fancrop) |
| `au_1, au_2, au_4, au_6, au_9, au_12, au_25, au_26` | OpenFace 3.0 AU head outputs (openface3, openface3_selfdet) |

LibreFace returns only a hard label. For `libreface` on CAFE, ChildEFES, NIMH-ChEFS, RaFD and
AffectNet-val the logit columns hold the **pre-sigmoid scores of its expression head**,
replayed on CPU from the cached penultimate features when the release was built (argmax
identical to `pred_label` on every row; the replay step itself is not part of this release, the
scores are). The common-class table (`tab:common`, `scripts/common_class_table.py`) uses
exactly these released scores for LibreFace's restricted argmax. For `libreface` on LIRIS-CSE (late window; re-run on CPU on
the same frames because the original per-sample file had been overwritten, reproducing the
published clip accuracy 0.300 exactly) and for `libreface_fancrop` no
feature cache exists, so the logits are the one-hot of the hard label (1.0 for the predicted
class, other columns empty).

Duplicate keys: a few source files are byte-identical copies of each other (1 duplicated key in
ChildEFES, 9 in AffectNet-val), so their rows share a `sample_key`. `join_local.py` maps such a key to
every local file with those bytes; the locally rebuilt AffectNet draw lists can contain the
same key twice for the same reason.

Rows are sorted by key, not in loader order (loader order follows file names, which encode the
label). EmoReact per-frame outputs are released for the four FAN models (emonet8 and
emotiefflib from the valence runs, ddamfn and openface3 from the state-detection runs), ABAW
per-frame outputs for emonet8 and emotiefflib; LibreFace's EmoReact state-detection numbers are
released as aggregates
(`results/*_emoreact_states.json`).

### 4.2 `splits/`

No child split membership is released (see "Participant-level split IDs" above). Instead,
`splits/README.md` defines every participant split the paper uses (which splits, sizes, seeds),
and `src/childaffect/keys.py::paper_splits` implements them exactly as the research code does:

* deterministic: sort the native participant IDs, last 30% = test (`improve_ab.py`, `linear_probe.py`, `adult_probe.py` seed 0; `tab:probe`, `tab:fix`);
* `stage_a_robust` seeds 0-9: `np.random.RandomState(seed)` shared across cafe, childefes,
  nimh_chefs, rafd in that order, shuffle the sorted IDs, first 30% = test;
* `adult_probe` seeds 1-9 (CAFE): `np.random.default_rng(seed).choice(sorted IDs, 30%)`.

Rebuild them from your licensed copy (the build verified that this reproduces the research
code's splits exactly, split by split):

```bash
python scripts/join_local.py --splits
# -> <output_root>/splits/{cafe,childefes,nimh_chefs,rafd}.json   (subject_key lists; keep local)
```

A missing dataset does not block the others: the shared random stream is advanced by the
published participant counts.

The AffectNet images drawn by the adult arm of `adult_probe.py` are not released either:
each draw is class-matched to a CAFE test set, so it would reveal that set's class histogram.
`join_local.py --splits` rebuilds them (seeds 1-9, per model, as `sample_key` lists in
`<output_root>/splits/affectnet_adult_probe.json`) from your CAFE and AffectNet copies
(`keys.affectnet_train_sample`, `keys.adult_probe_draws`; verified at build time against the
research replay). LibreFace's draws additionally need its MediaPipe crop cache
(`<cache_root>/libreface_aligned`, created by LibreFace's feature extraction).

### 4.3 `results/`

Aggregate JSON written by the scripts, reduced for release (strict JSON: missing values are
`null`, never `NaN`):

* Per-model files (`{model}_{dataset}.json`, `anval_{model}_raw.json`,
  `{model}_emoreact_states.json`) keep **overall metrics only**: accuracy, balanced accuracy,
  macro-F1, V/A CCC/PCC/RMSE, AUC/AP, sample and `no_face` counts. Demographic and label slices,
  confusion matrices, per-class recall and per-state positive counts are removed: combined with
  the per-sample files (or differenced between model variants with different `no_face` rows)
  they could reveal individual labels or demographics.
* `macro_f1_present` is the macro-F1 used in the paper's tables: F1 averaged over the classes
  present in the true **or** the predicted labels (a predicted class that never occurs scores
  F1 = 0). It was computed from each confusion matrix before the matrix was removed.
  `macro_f1` is the scripts' original variant over the true classes only.
* Demographic information appears only in `demographics_full.json` (subgroup aggregates) and,
  as aggregate skin-tone bands without any race or per-child field, in `skin_tone_ita.json`
  (below). In `demographics_full.json`, every subgroup, contrast and per-model
  cell covering fewer than 5 children is **suppressed (<5 children)**, i.e. removed; where a
  single subgroup was suppressed, a second one ("unknown") is suppressed as well so the hidden
  cell cannot be recovered as total minus the rest. `n_subgroups_suppressed` records how many
  (CAFE race and age slices).
  For slices whose subgroups overlap (a child contributes images to both, e.g. mouth
  open/closed, gaze direct/averted) or where a subgroup misses only 1-4 of the dataset's
  children, the child counts (`n_children`, contrast `n_kids`) are withheld
  (`n_children_withheld`) and only image counts are given: together with the per-sample
  files they would single out those few children.
* `common_class_table.json`: `n_subjects` is withheld for cells where 1-4 participants of a
  dataset have no image in the common classes (ChildEFES).
* `skin_tone_ita.json`: overall tone-accuracy correlations and the tone bands; the per-race
  block is removed and two bands are suppressed (one with fewer than 5 children, the other as
  its complement).
* `anval_libreface_raw.json` is recomputed from the per-sample file released here (the five
  chunked LibreFace runs: 3976 scored, 24 no_face, accuracy8 .436 as in the paper). An earlier
  merged re-run of the same model differs in 5 rows (MediaPipe alignment run-to-run) and is not
  released.
* Not released: superseded pre-paper EmoNet runs (`emonet_*.json`) and the per-chunk LibreFace
  AffectNet files.

**Release filtering.** The files above are the scripts' outputs after a filtering step of the
release build (not part of this repository): per-model files are reduced to the overall
metrics listed above, then the suppression rules above are applied to `demographics_full.json`,
`common_class_table.json` and `skin_tone_ita.json`, and a final check rejects any released
child/subject count under 5 or any count whose complement to the dataset total is 1-4.
Re-running the scripts yourself (section 5) gives the **unfiltered** output, so
`demographics_full.py`, `common_class_table.py` and `skin_tone_ita.py` write it to
`<output_root>/results/*_local.json` (`demographics_full_local.json`,
`common_class_table_local.json`, `skin_tone_ita_local.json`), never under the released names.
These local files contain unsuppressed small cells (and, for skin tone, per-child values):
**keep them local, do not share or publish them.**

**No released script regenerates the paper's tables or figures**; the figure/LaTeX scripts
are not part of this release. The aggregates hold the numbers. Where they come from:

| paper | file(s) | keys |
|---|---|---|
| `tab:childimg` | `{model}_{cafe,childefes,nimh_chefs,rafd}.json` | `classification.accuracy`, `classification.macro_f1_present` |
| `tab:an8` | `anval_{model}_raw.json` | `accuracy8`, `accuracy7_no_contempt`, `valence.CCC`, `arousal.CCC` |
| `tab:preproc` | `openface3_selfdet_*.json`, `libreface_fancrop_*.json` | as `tab:childimg` |
| `tab:common` | `common_class_table.json` | `cells` |
| `tab:bias`, supp. bias | `demographics_full.json` | `slices`, `contrasts` (small cells suppressed, see above) |
| `tab:probe` | `adult_probe_{model}_cafe.json` | `rows[0]` (seed 0 = deterministic split): `child_zeroshot`, `child_probe` |
| supp. probe (10 seeds, adult arm) | `adult_probe_{model}_cafe.json`, `adult_probe_ALL_cafe.json` | `summary` |
| multi-seed / cross-dataset refit | `stage_a_robust*.json` | `seeds`, `crossdata` |
| data-efficiency figure (numbers) | `dataeff_{model}.json`, `stage_a_extras.json` | |
| LIRIS-CSE (late window) | `{model}_liris_cse.json`, `liris_cse_bootstrap_participant.json` (cluster-bootstrap CI of the gain over the "always happy" baseline) | `classification` (frames), `clip_level` (majority vote) |
| EmoReact | `{model}_emoreact_states.json` (state AUC/AP), `{emonet8,emotiefflib}_emoreact.json` (valence) | `macro.AUC`; `valence.per_clip.CCC` |
| AU26 analysis, supp. AU-LOO | `au_loo.json` | `results` |
| skin tone (ITA) | `skin_tone_ita.json` | `correlations`, `bands` |
| Aff-Wild2 V/A | `{emonet8,emotiefflib}_abaw.json` | `valence`, `arousal`, `mean_CCC` |

Example, `tab:childimg` from the aggregates:

```python
import json
for m in ["emonet8", "emotiefflib", "ddamfn", "openface3", "libreface"]:
    cells = []
    for d in ["rafd", "childefes", "nimh_chefs", "cafe"]:
        c = json.load(open(f"results/{m}_{d}.json"))["classification"]
        cells.append(f"{c['accuracy']:.3f} ({c['macro_f1_present']:.2f})")
    print(m, " ".join(cells))
```

## 5. Reproducing per-sample analyses (licensees)

With your own copy of the datasets, recompute the keys and join:

```bash
export CHILDAFFECT_DATA_ROOT=/path/to/datasets
python scripts/join_local.py                    # match rate per file
python scripts/join_local.py --write-jsonl      # writes outputs/predictions/*.jsonl
python scripts/join_local.py --splits             # paper splits as local subject_key lists
python scripts/demographics_full.py             # tab:bias  -> results/demographics_full_local.json
python scripts/common_class_table.py            # tab:common -> results/common_class_table_local.json
python scripts/au_loo.py                        # AU26 leave-one-out
```

The `*_local.json` outputs are unsuppressed (exact counts of every subgroup, including cells
with fewer than 5 children): keep them on your machine and do not share them (see "Release
filtering" in 4.3). The released `results/` files are the filtered versions.

`common_class_table.py` takes LibreFace's class scores only from the released predictions
(the `logit_*` columns of `libreface_{dataset}.csv.gz`, carried into the per-sample files by
`join_local.py --write-jsonl`); no feature cache is needed. If those files hold LibreFace's
one-hot labels instead (e.g. after re-running `eval_model.py` yourself), it stops and asks you
to run `join_local.py --write-jsonl`; it also stops if the argmax of any score vector differs
from the stored `pred_label`.

`demographics_full.py` and `common_class_table.py` import torch (the CPU wheel is enough);
`au_loo.py`, `error_mechanism.py` and `bias_analysis.py` read the jsonl files written by
`--write-jsonl`; `diag_va_channel.py` needs the feature cache. `stage_a_robust.py` and
`stage_a_extras.py --mode dataeff` run without torch on cached features.

Run from a clone, `join_local.py` writes no `__pycache__/` (it disables bytecode caching);
for the other scripts set `PYTHONDONTWRITEBYTECODE=1` if you want the tree to stay clean
(`.gitignore` covers `__pycache__/` anyway).

`join_local.py` hashes your files the same way (`src/childaffect/keys.py`), reports matched rows
and participants, and with `--write-jsonl` rebuilds the pipeline's internal per-sample files with
your local paths, labels and metadata, which the analysis scripts read. A file that differs by
even one byte from the copy we used (re-encoded, re-downloaded in another format) will not match.

Full re-run from the images (GPU):

```bash
for m in emonet8 emotiefflib ddamfn openface3 libreface; do
  for d in cafe childefes nimh_chefs rafd liris_cse; do
    python scripts/eval_model.py --model $m --dataset $d             # <output_root>/predictions/{m}_{d}.jsonl
  done
  python scripts/eval_affectnet.py --model $m                         # .../anval_{m}_raw.jsonl (AffectNet-val)
  python scripts/improve_ab.py --model $m --stage a                   # caches features (needed below), tab:fix
done
python scripts/eval_emoreact_states.py --model emotiefflib
python scripts/adult_probe.py --all                                   # tab:probe (CPU, cached features)
python scripts/stage_a_robust.py --mode both --seeds 10
python scripts/stage_a_extras.py --mode dataeff
```

`adult_probe.py --all` reads, for every model, the CAFE and AffectNet-val per-sample files
(`{model}_cafe.jsonl`, `anval_{model}_raw.jsonl`) and the cached features. The loop above
writes them; alternatively take them from the released predictions with
`python scripts/join_local.py --write-jsonl --datasets cafe affectnet_val` (the features still
come from `improve_ab.py`).

**Stage names.** Several scripts and their output name the steps of the paper's head-recalibration
experiments (Sec. 7) as stages: **a** = refit the expression head on frozen features
(`improve_ab.py --stage a`, `stage_a_robust.py`, `stage_a_extras.py`), **b** = map the frozen
model's class posterior to valence/arousal (`improve_ab.py --stage ab`), **c** = fine-tune the
backbone (`finetune.py`, `finetune_emonet.py`), **d** = fit a fresh V/A map on the fine-tuned
features (`stage_d.py`).

Run CPU probe scripts with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

## 6. What is not released, and why

* **Images, video frames, face crops**: the datasets' licenses forbid redistribution.
* **Ground-truth labels, participant demographics, native file names and subject/clip IDs**:
  they are part of the licensed datasets (several file-name schemes encode label, sex, race or
  age; EmoReact clip names point to public online videos). Licensees recover all of them
  locally through `join_local.py`.
* **Frozen features (`*.npz`), recalibrated head weights and fine-tuned weights**: derived
  from licensed images and labels (features are partly invertible towards faces). With your
  own licensed copies you can train them with the released scripts: the recalibrated
  (adult + child) expression heads are a `StandardScaler` + logistic-regression head on frozen
  features, refit in seconds on CPU once the features are cached (the first run of
  `improve_ab.py` extracts and caches them on the GPU). The scripts fit the heads in memory and
  report metrics; they write no head files, so to keep a head, save the fitted scaler and
  classifier yourself (e.g. `joblib.dump`). Heads are fit by `improve_ab.py --stage a`
  (single split, `tab:fix`), `stage_a_robust.py` (seeds, cross-dataset; its default adult
  anchor is 8000 images, pass `--n_adult 43553` for the full AffectNet-train sample of
  `tab:fix`) and `stage_a_extras.py` (data efficiency); the fine-tuned backbones come from
  `finetune.py` / `finetune_emonet.py` (GPU, AffectNet + child training data). See section 5 for the commands.
* **Per-child skin-tone (ITA) values, per-race ITA, small demographic cells, confusion
  matrices and label/demographic slices of the per-model results**: they describe individual
  children or can be differenced down to them (see 4.3).
* **Third-party model code and weights**: fetched from upstream at pinned versions instead.
* **Raw run logs**.

Known gaps relative to a full one-command reproduction: tables and figures are not
regenerated by released code (numbers are read from `results/`); the single-run refit sweep
behind `tab:fix` and the adult/child frontier figure were logged, not saved as JSON; per-sample
probe/refit predictions were not stored; EmoReact per-frame outputs exist for four of the five
models (not LibreFace).

## 7. Ethics and intended use

Affect predictions are not ground-truth internal states. They should not drive diagnostic,
disciplinary or access decisions about children; any deployment requires consent, human
oversight and validation in the target population. This release is for research on the
robustness and fairness of affect recognition. The child datasets were collected by their
creators under their own consent and ethics procedures; we contact no participants and
redistribute no data.

## 8. License and citation

Code: MIT (`LICENSE`). Data files in `predictions/`, `splits/`, `results/`: CC BY-NC 4.0
(`LICENSE-DATA`). Please cite the paper (`CITATION.cff`):

```bibtex
@inproceedings{hallmen2027whoseface,
  author    = {Tobias Hallmen and Robin-Nico Kampa and Elisabeth Andr{\'e}},
  title     = {Whose Face Is It Anyway? A Multi-Model Audit of Facial Affect Recognition on
               Children, and Why the Gap Is the Head, Not the Features},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
  note      = {arXiv:2610.08279}
}
```

Related work:

* T. Hallmen et al. **Validating Child Facial Valence in Classroom Video: Temporal Pooling and
  Interpretable Features.** IEEE FG 2027. [arXiv:2612.29485](https://arxiv.org/abs/2612.29485),
  code: https://github.com/saveli/child-valence-instrument
* T. Hallmen et al. **Parsed Text Understates Vision-Language Models: From Below to Above Expert
  Agreement on Fine-Grained Facial Emotion.** IEEE FG 2027.
  [arXiv:2610.08162](https://arxiv.org/abs/2610.08162)
* DISCOVER (Hallmen et al., Frontiers in Digital Health 2025, doi:10.3389/fdgth.2025.1638539).
  Four of the five audited models (EmoNet, EmotiEffLib, LibreFace, OpenFace 3.0) are available
  as DISCOVER modules at https://github.com/hcmlab/discover-modules, with their native
  (zero-shot) heads only; the recalibrated heads of this paper are not part of them.

Questions and issues: please use the GitHub issue tracker.

Release built 2026-12-21.
