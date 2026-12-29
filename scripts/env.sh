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
export PYTHONPATH="$MAGI2_REPO/src:$MAGI2_UPSTREAM_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MAGI2_PYTHON="${MAGI2_PYTHON:-$MAGI2_REPO/.venv/bin/python}"
read -r -a node_ips <<< "$MAGI2_IPS"
read -r -a node_names <<< "$MAGI2_HOSTS"
[[ ${#node_ips[@]} == 4 && ${#node_names[@]} == 4 && $MAGI2_RANK =~ ^[0-3]$ ]] || {
    echo "Specify four hostnames, four IPs and a rank in 0..3" >&2
    return 2
}
export MASTER_ADDR="${node_ips[0]}"
