#!/usr/bin/env bash
# External dependencies only. This script does not clone, download or accept licenses.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
revision=7d76568cc97cae2c9788b4173a9a31cbf7e2f91c
if [[ ${1:-} == --instructions ]]; then
    cat <<'COMMANDS'
Read the MAGI Model Community License Agreement v1.0 before obtaining MAGI-2.
Commercial use requires separate written permission. Review each component's terms.
Run the following yourself after sourcing scripts/env.sh, with HF_HUB_OFFLINE unset
for the download commands. Use external directories, outside this repository.

git clone https://github.com/SandAI-org/MAGI-2.git "$MAGI2_UPSTREAM_DIR"
git -C "$MAGI2_UPSTREAM_DIR" checkout --detach 7d76568cc97cae2c9788b4173a9a31cbf7e2f91c
hf download sand-ai/MAGI-2 --local-dir "$MAGI2_SOURCE_DIR/base"
hf download Qwen/Qwen3.5-27B --local-dir "$MAGI2_SOURCE_DIR/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MAGI2_SOURCE_DIR/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$MAGI2_SOURCE_DIR/ear_vae"
# Optional comparison decoder
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$MAGI2_SOURCE_DIR/turbo_vae"
COMMANDS
    exit 0
fi
for file in LICENSE NOTICE configs/magi2.json inference/model/magi2.py inference/pipeline/pipeline.py; do
    [[ -f "$MAGI2_UPSTREAM_DIR/$file" ]] || {
        echo "Missing upstream $file. See scripts/setup_upstream.sh --instructions" >&2
        exit 1
    }
done
if [[ -e "$MAGI2_UPSTREAM_DIR/.git" ]]; then
    [[ $(git -C "$MAGI2_UPSTREAM_DIR" rev-parse HEAD) == "$revision" ]] || {
        echo "Expected upstream revision $revision" >&2
        exit 1
    }
else
    echo "Upstream files found. Verify archive revision $revision separately." >&2
fi
