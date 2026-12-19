# Language-modeling Fisher: one new MMLU recovery arm

Controlled comparison against the existing matched Group Taylor run. **Train
only the new LM-Fisher adapter for 400 optimizer steps**. Existing Dense,
Pruned, Standard FT and MMLU-Fisher (lambda=0.1) results are reused.

The same pinned Qwen2.5-1.5B, Group Taylor mask, original 1024/128/600
MMLU train/validation/test manifests, seed, ordered training batches, LoRA rank
16/alpha32, learning rate/schedule, MMLU four-choice CE plus 0.25 choice KD
and 0.1 Fisher regularization are retained. Only the diagonal activation Fisher
coefficients in the training regularizer are changed. The regularizer is still
applied at zero-based blocks 6,13,20,26 to the MMLU prompt final token.

## LM Fisher

Calculate the empirical mean squared gradient of next-token CE with respect
to the final-context-token residual activation of each of the four blocks, in
the frozen dense teacher. Use **128 disjoint 128-token contexts plus a target
next token from the pinned WikiText-2 TRAIN split** (not the test corpus).
Normalize each layer's diagonal weights to mean 1, matching the original
MMLU Fisher estimator. This is a language-modeling objective Fisher proxy,
not a proven universal capability metric.

If the previous gradient diagnostic has already saved matching WikiText
gradients, the script verifies its source/configuration and exact calibration
rows and reuses those gradients. Otherwise it calculates the 128 gradients
itself. It stores the calibration manifest, compact normalized weights and
provenance. Original MMLU Fisher weights are still used for the MMLU
Fisher-shift evaluation metric, making the metric comparable across arms.

## Run on the existing RunPod

Wait for the previous diagnostics on the same GPU to finish. Keep
`/workspace/ood_fisher_run` (original mask, MMLU and OOD files).
Uses the already-installed dependencies.

```bash
cd /workspace/Shift_pruning_project
git pull
nohup bash ood_lm_fisher/run.sh > /workspace/ood_lm_fisher.log 2>&1 < /dev/null &
echo $! > /workspace/ood_lm_fisher.pid
```

```bash
tail -f /workspace/ood_lm_fisher.log
```

Rerunning the same command after an interruption reuses the compact Fisher
weights, completed training/adapter and completed evaluation. No old recovery
model is trained again. The dense teacher is loaded to estimate weights if
needed, to train the new adapter, and to obtain OOD hidden-state reference
probes. Old baseline full evaluations are not rerun.

## Outputs

`/workspace/ood_lm_fisher_run/ood/comparison.csv`: Dense, Pruned, Standard FT,
MMLU Fisher FT, LM Fisher FT, evaluated on the same original MMLU (600),
HellaSwag (1000), PIQA (1838), and full WikiText test PPL and layer shifts.

- paired_accuracy.csv: paired accuracy changes, bootstrap CIs, McNemar p-values
- paired_ppl.csv: paired NLL differences and exploratory 16-window block-bootstrap
  CI of relative PPL differences (not uncertainty over training seeds)
- delta_vs_standard_ft.csv and delta_vs_fisher_ft.csv
- performance.png and nmse.png
- lm_fisher_ft/: per-example, per-window, per-layer, and summary output
- mmlu/fisher_source_comparison.json: layer-wise cosine of the two normalized
  Fisher weight vectors
- lm_fisher_weights.npz and lm_fisher_provenance.json

The result is a single-seed test of an isolated Fisher source change. Do not
select the Fisher source based on OOD test performance and claim unbiased
test superiority. The baseline comparison is specifically λ=0.1.

## Package results

```bash
cd /workspace
tar --exclude='*.safetensors' --exclude='*.pt' \
  -czf ood_lm_fisher_analysis.tar.gz \
  ood_lm_fisher_run ood_lm_fisher.log
```
