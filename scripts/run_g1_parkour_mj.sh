#!/usr/bin/env bash
set -euo pipefail

onboard_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$onboard_root"
export PYTHONPATH="$onboard_root${PYTHONPATH:+:$PYTHONPATH}"

exec python scripts/g1_parkour.py \
  --logdir "$onboard_root/models/g1_parkour_2026-09-09_10-30-48_50000" \
  --startup_step_size 0.05 \
  --kpkd_factor 1.0 \
  "$@"
