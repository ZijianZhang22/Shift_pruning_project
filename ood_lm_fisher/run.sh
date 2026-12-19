#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python "$HERE/run.py" --original "${1:-/workspace/ood_fisher_run}" --out "${2:-/workspace/ood_lm_fisher_run}" --diagnostics "${3:-/workspace/ood_fisher_diagnostics_run/gradients}"
