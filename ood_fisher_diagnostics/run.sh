#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIGINAL="${1:-/workspace/ood_fisher_run}"
OUT="${2:-/workspace/ood_fisher_diagnostics_run}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python "$HERE/gradient_similarity.py" --original "$ORIGINAL" --out "$OUT/gradients"
python "$HERE/scale_scan.py" --original "$ORIGINAL" --out "$OUT/scales"
