#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
INPUT="${1:-$PWD/fresh_inputs.json.gz}"
OUT="${2:-/workspace/recovery_cross400}"
EXPECTED="2360e81342c6e896dc5f6f44484bfa6e25bc386f922c2efc5ac953a609eb07d1"
if [[ ! -f "$INPUT" ]]; then
  echo "Missing original Fresh400 archive: $INPUT" >&2
  exit 2
fi
printf '%s  %s\n' "$EXPECTED" "$INPUT" | sha256sum --check
python -m pip install -r requirements.txt
ARGS=(--inputs "$INPUT" --out "$OUT" --stage cross --masks sap_mse sap_pca sap_fisher --steps 400 --test-limit 600)
python -u run_recovery.py "${ARGS[@]}" --dry-run
python -u run_recovery.py "${ARGS[@]}"
