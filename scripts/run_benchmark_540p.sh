#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$MAGI2_PYTHON" "$MAGI2_REPO/scripts/benchmark.py" "$@"
