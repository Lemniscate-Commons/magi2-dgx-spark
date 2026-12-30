#!/usr/bin/env bash
# Source from the repository root. Only load a configuration you trust.
MAGI2_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export MAGI2_REPO
export MAGI2_ENV="$(realpath "${MAGI2_ENV:-$MAGI2_REPO/configs/cluster.env}")"
set -a
source "$MAGI2_ENV" || { set +a; return 1; }
set +a
: "${MAGI2_UPSTREAM_DIR:?}" "${MAGI2_MODEL_DIR:?}" "${MAGI2_RUN_DIR:?}" "${MAGI2_RANK:?}"
export MAGI2_SOURCE_DIR="${MAGI2_SOURCE_DIR:-$MAGI2_MODEL_DIR}"
export MAGI2_CKPT_ROOT="$MAGI2_MODEL_DIR"
export PYTHONPATH="$MAGI2_REPO/src:$MAGI2_UPSTREAM_DIR"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MAGI2_PYTHON="${MAGI2_PYTHON:-$MAGI2_REPO/.venv/bin/python}"
read -r -a node_ips <<< "$MAGI2_IPS"
read -r -a node_names <<< "$MAGI2_HOSTS"
[[ ${#node_ips[@]} == 4 && ${#node_names[@]} == 4 && $MAGI2_RANK =~ ^[0-3]$ ]] || {
    echo "Specify four hostnames, four IPs and a rank in 0..3" >&2
    return 2
}
export MASTER_ADDR="${node_ips[0]}"

# Keep build artifacts outside the checkout and independent from model outputs.
cache_base="${MAGI2_CACHE_ROOT:-$MAGI2_RUN_DIR/.cache/rank-$MAGI2_RANK}"
[[ $cache_base == /* ]] || { echo "MAGI2_CACHE_ROOT must be absolute" >&2; return 2; }
export MAGI2_CACHE_ROOT="$cache_base"
export TMPDIR="$cache_base/tmp" XDG_CACHE_HOME="$cache_base/xdg" TORCH_HOME="$cache_base/torch"
export TORCH_EXTENSIONS_DIR="$cache_base/extensions"
export TRITON_HOME="$cache_base" TRITON_CACHE_DIR="$cache_base/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache_base/inductor" CUDA_CACHE_PATH="$cache_base/cuda"
# Use one authoritative spelling. The native allocator must not enable
# expandable segments on this RoCE setup.
if [[ -n ${PYTORCH_ALLOC_CONF:-} && -n ${PYTORCH_CUDA_ALLOC_CONF:-} &&
      $PYTORCH_ALLOC_CONF != "$PYTORCH_CUDA_ALLOC_CONF" ]]; then
    echo "Conflicting allocator settings. Set PYTORCH_ALLOC_CONF only." >&2
    return 2
fi
alloc="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-backend:native}}"
unset PYTORCH_CUDA_ALLOC_CONF
if [[ ${alloc,,} =~ expandable_segments[[:space:]]*:[[:space:]]*(true|1) ]]; then
    echo "Expandable segments are unsupported by the verified IB configuration." >&2
    return 2
fi
export PYTORCH_ALLOC_CONF="$alloc"
if [[ -n ${MAGI2_NCCL_LIBRARY:-} ]]; then
    [[ $MAGI2_NCCL_LIBRARY == /* && -f $MAGI2_NCCL_LIBRARY && -r $MAGI2_NCCL_LIBRARY &&
       ! $MAGI2_NCCL_LIBRARY =~ [[:space:]:] ]] || {
        echo "Provide an absolute, readable MAGI2_NCCL_LIBRARY without whitespace or colons" >&2
        return 2
    }
    MAGI2_NCCL_LIBRARY=$(realpath -- "$MAGI2_NCCL_LIBRARY")
    export MAGI2_NCCL_LIBRARY
    preload=$MAGI2_NCCL_LIBRARY
    previous_preload=${LD_PRELOAD:-}
    read -r -a entries <<< "${previous_preload//:/ }"
    for entry in "${entries[@]}"; do
        [[ $entry == "$MAGI2_NCCL_LIBRARY" ]] && continue
        [[ $entry != *libnccl.so* ]] || { echo "Conflicting NCCL preload" >&2; return 2; }
        preload="$preload:$entry"
    done
    export LD_PRELOAD=$preload
fi
