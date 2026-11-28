#!/usr/bin/env bash
set -euo pipefail

onboard_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$onboard_root"
export PYTHONPATH="$onboard_root${PYTHONPATH:+:$PYTHONPATH}"

exec python scripts/g1_navigation.py \
  --logdir "$onboard_root/models/g1_navigation_cmdhist8_2026-11-27_10-41-09_30000" \
  "$@"
