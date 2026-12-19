#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$HERE")"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python "$HERE/run.py" "$@"
