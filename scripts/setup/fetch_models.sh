#!/usr/bin/env bash
# Fetch the third-party model code and weights at the versions used in the paper.
# Nothing fetched here is part of, or redistributed by, this repository; each keeps its own
# license (see README "Models"). Run from anywhere; installs into ./external/.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p external

# EmoNet (Toisoul et al. 2021). Code AND weights: CC BY-NC-ND 4.0. Used unmodified.
[ -d external/emonet ] || git clone https://github.com/face-analysis/emonet external/emonet
git -C external/emonet checkout --quiet 49eef301513686d6cfd8304682d3ba7216baf398

# DDAMFN++ (Zhang et al. 2023). The upstream repository has NO license (all rights reserved):
# fetch and use it at your own discretion, for evaluation only. Checkpoint used:
# DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth (tracked in the upstream repo).
[ -d external/ddamfn ] || git clone https://github.com/SainingZhang/DDAMFN external/ddamfn
git -C external/ddamfn checkout --quiet cebfe5c5969b7d1fd64ecd775e318d3834ca76bb

# OpenFace 3.0 (pip package `openface-test`); weights from the Hugging Face model repo,
# pinned to the revision used. Check the model card for its license before use.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="nutPace/openface_weights", repo_type="model",
                  revision="3844412b54706ed0a930b99589508ed3c101f39e",
                  local_dir="external/openface3/weights")
PY

# LibreFace (pip `libreface==0.2.0`, USC research-only license) downloads its weights
# (gdown) and the MediaPipe face_landmarker.task (Apache-2.0) into external/libreface on
# first use. EmotiEffLib (pip `emotiefflib==1.1.1`, Apache-2.0) downloads its weights on
# first use. Nothing to do here for either.
echo "models fetched into ./external"
