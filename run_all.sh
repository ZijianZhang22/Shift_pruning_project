#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
INPUT="${1:-/workspace/recovery_inputs.json.gz}"
OUT="${2:-/workspace/recovery400}"
STAGE="${3:-all}"
python -u run_recovery.py --inputs "$INPUT" --out "$OUT" --stage "$STAGE"
