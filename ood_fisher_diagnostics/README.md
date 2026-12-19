# Inference-only adapter sweep and cross-task gradient geometry

Two follow-up diagnostics on the completed `ood_fisher` experiment. Neither runs an
optimizer or modifies model weights/adapters on disk. The original run directory,
mask, MMLU split, LoRA adapter hashes and OOD evaluation manifest are verified
before use.

## Run on the original RunPod

Wait until any other training on the same GPU has finished. The original
`/workspace/ood_fisher_run` must still contain the original mask, MMLU results,
adapters and OOD manifest. The small analysis tarball is not sufficient.

```bash
cd /workspace/Shift_pruning_project
git pull
set -o pipefail
bash ood_fisher_diagnostics/run.sh 2>&1 | tee /workspace/ood_fisher_diagnostics.log
```

This reuses the dependencies installed for `ood_fisher`.
Both diagnostics can be run separately, in either order:

```bash
python ood_fisher_diagnostics/gradient_similarity.py
python ood_fisher_diagnostics/scale_scan.py
```

A cheaper scale pilot (choose a distinct output directory; cannot resume full
sweep in that same directory):
```bash
python ood_fisher_diagnostics/scale_scan.py --scales 0.5 --out /workspace/ood_fisher_diagnostics_run/scale_pilot
```

## Diagnostic 1: LoRA scale

For each previously trained adapter (ordinary FT and Fisher lambda=0.1), set
the LoRA multiplier to 0, 0.25, 0.5, 0.75, 1.0 times its original alpha/r
scaling, without changing the rank, weights, mask or data. The 0 and 1 endpoints
reuse the original pruned/full-adapter results. Six interior points are newly
evaluated. Each point uses the same 600 MMLU examples, all originally locked
HellaSwag/PIQA examples, complete WikiText-2 test tokens, and the same OOD probes.
MMLU accuracy and layer metrics use the original prompts and scoring convention;
MMLU-specific Fisher-weighted shift is not recomputed for new scales.
A full sweep still takes inference time, particularly for WikiText PPL.

Outputs: `scales/scale_comparison.csv`, `scale_paired_accuracy.csv`,
`scale_performance.png`, `scale_nmse.png`, and individual scale folders.
Scale 0/1 values come from the original experiment; tiny implementation/rounding
differences are possible in intermediate recomputed shift measurements.

## Diagnostic 2: independent cross-task gradient geometry

Use the same frozen dense Qwen2.5-1.5B teacher, with all parameters frozen.
Obtain per-example gradients of the task loss with respect to each of the
28 residual-stream block outputs, evaluated at the last context token.
Only gradients with respect to activations are computed; no training occurs.

- MMLU: original first 128 auxiliary_train recovery rows, exactly matching
  the original diagonal Fisher sampling and 4-choice CE objective.
- HellaSwag / PIQA: 128 deterministic samples from the pinned dataset's **train**
  split, never the held-out evaluation rows. Exact normalized prompt duplicates
  against the locked evaluation slice are excluded. Reformat as lettered
  multiple-choice questions using the same answer-token CE convention as MMLU
  (PIQA has two options rather than four). This is a diagnostic objective, not
  the native continuation-likelihood evaluation protocol.
- WikiText: 128 nonoverlapping 128-token contexts from pinned **train** text,
  predict the following token using full-vocabulary CE. This is last-token
  next-token loss, not the full-corpus sliding-window PPL calculation.

For every layer, compute:
1. Cosine and Spearman rank correlation of diagonal Fisher (mean squared gradients).
2. Jaccard overlap of the top 10% of Fisher coordinates.
3. Cosine of the mean row-normalized gradient direction.
4. Leading gradient subspace overlap, mean squared canonical correlations,
   rank 16, calculated from row-normalized per-example gradients.
5. Within-task split-half reliability, with 64 examples per half by default.

Compare MMLU-to-other-task similarities to the previously measured Fisher-vs-FT
NMSE reductions by layer. Correlations across 28 dependent layers are
**descriptive**, without claims of independent statistical significance.
Task gradient objectives, prompts, number of choices and sampling noise can
affect geometry; an association would not establish causality.

Outputs: `gradients/gradient_similarity_by_layer.csv`,
`gradient_similarity_summary.csv`, `gradient_similarity_constrained_layers.csv`,
`within_task_split_half.csv`, `gradient_vs_ood_layer_shift.csv`,
`gradient_vs_shift_correlations.csv`, heatmaps, and locked calibration manifest.
Raw gradient arrays are saved as compressed NPZ for future analysis, without
being required in the lightweight results archive.

## Package results

```bash
cd /workspace
tar --exclude='*_gradients.npz' -czf ood_fisher_diagnostics_analysis.tar.gz \
  ood_fisher_diagnostics_run ood_fisher_diagnostics.log
```

No test data is used to train/adapt a model. The scale scan explores trade-offs on
the existing held-out benchmarks; selecting a new scale based on these results
would require separate validation or a fresh test before unbiased claims.
