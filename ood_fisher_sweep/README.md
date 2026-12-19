# Fisher loss weight sweep

Adds **only two new recovery arms**, lambda=0.01 and 1.0, to a completed
`ood_fisher` experiment. No repeated baseline recovery, new pruning mask, or OOD
sampling. The original folder and its results are read-only. All four recovery
arms use identical MMLU data and frozen teacher, matched Group Taylor mask,
400 optimizer steps, LoRA configuration, seed 42, and four shift layers
[6,13,20,26]. The only experimental factor is the Fisher loss coefficient.

## Run on the same RunPod

The original `/workspace/ood_fisher_run` must still exist, including its
`repo_matched_inputs.json.gz`, `mmlu/` results and `ood/eval_manifest.json.gz`.
If the old pod/storage was deleted, the small analysis tarball alone is not
sufficient for the exact-reuse protocol.

```bash
cd /workspace/Shift_pruning_project
git pull
set -o pipefail
bash ood_fisher_sweep/run.sh /workspace/ood_fisher_run /workspace/ood_fisher_sweep_run 2>&1 | tee /workspace/ood_fisher_sweep.log
```

Uses the dependencies already installed for `ood_fisher`; on a fresh compatible
PyTorch environment install `python -m pip install -r ood_fisher/requirements.txt`.

Optional verification without training:

```bash
python ood_fisher_sweep/sweep.py --stage check
```

Resume with the same run command. To do just evaluation after both recovery arms
are finished:

```bash
python ood_fisher_sweep/sweep.py --stage eval
```

The saved baseline metrics are reused. A dense model is loaded only to obtain
the original locked OOD probe reference and as the original teacher in each
new recovery; previously completed dense/pruned/base MC and PPL evaluations
are not rerun. The two new adapters are evaluated with the same fixed
HellaSwag (1000), PIQA (1838), and WikiText-2 (299077 predicted tokens in the
previous run) evaluation samples. Four layer-wise shift metrics plus output KL
are computed using the same 256 probes per OOD dataset and all 28 layers.

The training script is an isolated copy of the original run_recovery.py
(blob 2f2be95ca4f737e7d92dbdd51f6f273ba6ec2f1e) with only the loss coefficient
parameterized and the plan restricted to the Fisher arm. The Original
`run_recovery.py` and `ood_fisher` scripts are unchanged.

## Output

`/workspace/ood_fisher_sweep_run/ood/`:
- comparison.csv: all six model arms, including the four prior results.
- paired_accuracy.csv: paired bootstrap intervals and McNemar p-values.
- paired_ppl.csv: NLL delta and exploratory 16-window circular block bootstrap
  confidence interval for relative PPL change; not training-seed uncertainty.
- delta_vs_standard_ft.csv, delta_vs_fisher_ft.csv, delta_vs_pruned.csv
- lambda_performance.png and lambda_shift.png
- fisher_0p01/ and fisher_1p0/: new per-question, per-window, and per-layer results.

`training/fisher_0p01/` and `training/fisher_1p0/` contain separate configurations,
training histories, recovery adapters, checkpoints, and MMLU summaries.
`sweep_config.json` and `ood/new_adapters.json` lock input/results/model provenance.
No downstream OOD result is used for tuning or checkpoint selection in these runs.

Archive results (not large weights/checkpoints):

```bash
cd /workspace
tar -czf ood_fisher_sweep_analysis.tar.gz \
  ood_fisher_sweep_run/ood \
  ood_fisher_sweep_run/sweep_config.json \
  ood_fisher_sweep_run/training/fisher_0p01/summary.csv \
  ood_fisher_sweep_run/training/fisher_1p0/summary.csv \
  ood_fisher_sweep_run/training/fisher_0p01/repo_group_matched/fisher/training.csv \
  ood_fisher_sweep_run/training/fisher_1p0/repo_group_matched/fisher/training.csv \
  ood_fisher_sweep.log
```

This remains a single-seed pilot. A weight sweep can reveal a possible
preservation-performance trade-off, not establish cross-seed superiority.
