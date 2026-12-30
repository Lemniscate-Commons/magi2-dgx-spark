#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

run_id=""
config="$MAGI2_REPO/configs/sample_720p_i2av.example.json"
image=""
aspect=""
resolution=""
seconds=""
fps=""
keep_frac=""
cache_thresh="0.11"
dry_run=0
extra=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-id) run_id="$2"; shift 2 ;;
        --config) config="$2"; shift 2 ;;
        --image) image="$2"; shift 2 ;;
        --aspect) aspect="$2"; shift 2 ;;
        --resolution) resolution="$2"; shift 2 ;;
        --seconds) seconds="$2"; shift 2 ;;
        --fps) fps="$2"; shift 2 ;;
        --keep-frac) keep_frac="$2"; shift 2 ;;
        --cache-thresh) cache_thresh="$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --run-dir|--run-dir=*) echo "Use --run-id instead of --run-dir" >&2; exit 2 ;;
        *) extra+=("$1"); shift ;;
    esac
done

[[ -n $run_id ]] || { echo "--run-id is required" >&2; exit 2; }
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid --run-id (use [a-zA-Z0-9_-]+)" >&2; exit 2; }
run_dir="$MAGI2_RUN_DIR/$run_id"

args=(
    --config "$config"
    --run-dir "$run_dir"
    --shard-dense
    --split-dtype bf16
    --cache-thresh "$cache_thresh"
)
# Resolve policy defaults once in the Python CLI, including the v1.0 fallback.
[[ -n $keep_frac ]] && args+=(--keep-frac "$keep_frac")
# Only forward explicit CLI overrides so JSON config values are preserved by default.
[[ -n $resolution ]] && args+=(--resolution "$resolution")
[[ -n $aspect ]] && args+=(--aspect "$aspect")
[[ -n $seconds ]] && args+=(--seconds "$seconds")
[[ -n $fps ]] && args+=(--fps "$fps")
[[ -n $image ]] && args+=(--image "$image")
if [[ ${#extra[@]} -gt 0 ]]; then
    args+=("${extra[@]}")
fi
if [[ $dry_run == 1 ]]; then
    exec "$MAGI2_PYTHON" -m magi2_gb10.runtime.unified_resident "${args[@]}" --dry-run
fi
exec bash "$MAGI2_REPO/scripts/run_node.sh" "$MAGI2_RANK" unified "${args[@]}"
