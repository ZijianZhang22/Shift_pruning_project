#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT="${1:-/workspace/ood_fisher_run}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
cd "$ROOT"
python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA GPU required"
print("GPU:", torch.cuda.get_device_name(0))
PY
# Rebuild/reuse the same MMLU-calibrated Group Taylor mask with the original locked archive.
python prepare_repo_matched.py --inputs "$ROOT/fresh_inputs.json.gz" --out "$OUT/repo_matched_inputs.json.gz"
python "$HERE/train.py" --inputs "$OUT/repo_matched_inputs.json.gz" --out "$OUT/mmlu"
python "$HERE/evaluate.py" --inputs "$OUT/repo_matched_inputs.json.gz" --training "$OUT/mmlu" --out "$OUT/ood"
echo "Complete: $OUT/ood/comparison.csv"
