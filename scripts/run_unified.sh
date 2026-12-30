#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

run_id=""
extra=()
dry_run=0
request=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-id) run_id=${2:?missing run ID}; shift 2 ;;
        --run-id=*) run_id=${1#*=}; shift ;;
        --run-dir|--run-dir=*) echo "Use --run-id instead of --run-dir" >&2; exit 2 ;;
        --config|--jobs|--config=*|--jobs=*) request=1; extra+=("$1"); shift ;;
        --dry-run) dry_run=1; shift ;;
        *) extra+=("$1"); shift ;;
    esac
done
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "A path-safe --run-id is required" >&2; exit 2; }
if [[ $request == 0 ]]; then
    extra+=(--config "$MAGI2_REPO/configs/sample_720p_i2av.example.json")
fi
extra+=(--run-dir "$MAGI2_RUN_DIR/$run_id")
if [[ $dry_run == 1 ]]; then
    exec "$MAGI2_PYTHON" -B -m magi2_gb10.runtime.unified_resident "${extra[@]}" --dry-run
fi
exec bash "$MAGI2_REPO/scripts/run_node.sh" "$MAGI2_RANK" unified "${extra[@]}"
