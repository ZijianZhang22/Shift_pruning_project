# Layer-aware Fisher recovery: layer-location ablation

Test whether the placement of the four MMLU Fisher regularization layers
changes recovery, OOD performance and representation preservation. Compare
against the already completed same-mask Standard FT and uniformly spaced
MMLU Fisher (lambda=0.1). This is an isolated **MMLU-Fisher** ablation, not an
LM-Fisher source change.

| group | zero-based constrained layers | status |
|---|---|---|
| uniform | 6,13,20,26 | reused prior result |
| shallow | 0,2,4,6 | new |
| deep | 21,23,25,27 | new |
| middle | 10,12,14,16 | optional |

Fixed original model revision, exact MMLU data manifests, Group Taylor mask,
seed 42, 400 steps, ordered samples, LoRA rank/alpha, choice CE+KD, learning
rate, lambda 0.1 and the mean over exactly four constrained layers. Each group
estimates diagonal activation Fisher from the same 128 MMLU recovery-training
examples. Normalized per-layer weights have mean one. Only the regularizer's
layer indices change. All-layer shift metrics plus the original four-layer
MMLU Fisher-shift evaluation metric retain their fixed definitions.

## Run on the same RunPod

First let other GPU jobs finish. The old `/workspace/ood_fisher_run` is required.
The LM-Fisher source-only study is in `ood_lm_fisher/` and is independent.

```bash
cd /workspace/Shift_pruning_project
git pull
nohup bash ood_layer_fisher/run.sh > /workspace/ood_layer_fisher.log 2>&1 < /dev/null &
echo $! > /workspace/ood_layer_fisher.pid
```

```bash
tail -f /workspace/ood_layer_fisher.log
```

Default: **two** new recovery runs (shallow and deep, 400 steps each), no
baseline retraining. To include the optional middle group from the beginning:

```bash
nohup python -u ood_layer_fisher/run.py \
  --groups shallow middle deep \
  --out /workspace/ood_layer_fisher_all_run \
  > /workspace/ood_layer_fisher_all.log 2>&1 < /dev/null &
```

Use the same command to resume. Do not change the group list in a previously
locked output folder. The original data and baseline results are validated
and copied only as small metric files. Each new arm is evaluated on the
original exact MMLU / OOD manifest. Dense OOD hidden-state references are
collected once, not the original full baseline evaluations.

## Results

`ood/comparison.csv`, `paired_accuracy.csv`, `paired_ppl.csv`,
`delta_vs_fisher_ft.csv`, `delta_vs_standard_ft.csv`,
`region_shift.csv` (fixed bands 0–6, 7–13, 14–20, 21–27),
`all_layer_profiles.csv`, `layer_group_performance.png`,
`layer_group_profiles.png`. Separate training history, adapters and
per-example results for each new arm. The PPL confidence intervals are
exploratory block-bootstrap over windows, not training-seed uncertainty.

Because depth and spatial coverage differ between the uniform and localized
groups, this tests concrete layer-selection policies, not an independent
causal effect of depth alone. A single seed cannot establish generality.
Do not use the held-out test set to select a winning group and then report it
as an unbiased confirmation.

## Package results

```bash
cd /workspace
tar --exclude='*.safetensors' --exclude='*.pt' \
  -czf ood_layer_fisher_analysis.tar.gz \
  ood_layer_fisher_run ood_layer_fisher.log
```
