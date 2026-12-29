#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup_upstream.sh
# On NVIDIA images, opt in to a preinstalled CUDA PyTorch with SYSTEM_SITE_PACKAGES=1.
args=()
if [[ ${SYSTEM_SITE_PACKAGES:-0} == 1 ]]; then args+=(--system-site-packages); fi
"${PYTHON:-python3.12}" -m venv "${args[@]}" .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
source scripts/env.sh
CUDA_VISIBLE_DEVICES="" "$MAGI2_PYTHON" -B -c 'import torch, transformers, triton, comfy_kitchen
from magi2_gb10.runtime import stage_a_encode_tp4, stage_b_dit_ep4, stage_c_decode
assert not torch.cuda.is_initialized()
print("Imports OK", torch.__version__, transformers.__version__, triton.__version__)'
