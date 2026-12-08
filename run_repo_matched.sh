#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -m pip install --no-deps torch-pruning==1.6.1
python -u restore_fresh_data.py
python -u prepare_repo_matched.py
python -u run_recovery.py --inputs /workspace/repo_matched_inputs.json.gz --out /workspace/recovery_repo400 --masks repo_group_matched --stage all
