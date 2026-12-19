# Signed pruning-error subspace repair + norm-matched interventions

Pilot for the **existing locked** Qwen2.5-1.5B GroupTaylor mask. This directory
does not change prior training, masks, manifests or adapters. It is an
exploratory candidate, not a confirmed novel or successful algorithm.

## Run

On the original RunPod, after any GPU jobs finish:

```bash
cd /workspace/Shift_pruning_project
git pull
nohup bash directional_repair/run.sh --ood \
  > /workspace/directional_repair.log 2>&1 &
echo $!
tail -f /workspace/directional_repair.log
```

Requires /workspace/ood_fisher_run (the original locked manifest, mask, MMLU
and OOD results) and the existing ood_fisher dependencies. No prior LoRA
weights are needed for these new arms. Uses a frozen dense model and pruned
model concurrently during calibration, a BF16 CUDA GPU, no optimizer.
Default: layer 20 (zero-based), rank 16, 128 MMLU auxiliary_train prompts,
4 deterministic token positions per prompt, 64 MMLU validation prompts,
full-vocabulary teacher KL, and ridge coefficient 0.01 relative to average
training Gram diagonal. Same parameters for all bases. Default oracle
diagnostic uses a fixed seeded 256 of the original 600 MMLU test rows.
The learned repair evaluates all 600; --ood additionally evaluates the
same full HellaSwag 1000, PIQA 1838 and WikiText test as the original run,
including all 28-layer shifts. Five repair arms make full OOD evaluation
inference-intensive; there is no new 400-step training.

To run only the cheaper oracle diagnostic (can subsequently run all in same
directory), use:

```bash
bash directional_repair/run.sh --phase oracle
```

To run a MMLU-only repair pilot, use a different output directory:

```bash
bash directional_repair/run.sh --phase repair --out /workspace/directional_mmlu_pilot
```

To run at another fixed layer or compare choice-KL calibration, use a distinct
output directory, independently pre-specify the configuration (do not select
using the original test):
```bash
bash directional_repair/run.sh --ood --layer 26 --out /workspace/directional_layer26
bash directional_repair/run.sh --ood --objective choice --out /workspace/directional_choice
```

The pipeline locks parameters, fit provenance and the original manifest hashes.
Completed fit, validation scale selection, oracle CSV, and individual completed
repair summaries are reused. MMLU-only and full-OOD repair cannot share the
same output path, to prevent accidental reuse of incomplete evaluation.
If interrupted, rerun the exact command.

## Mathematics

On calibration rows, set e=h_pruned-h_dense at the chosen block output and
g=d KL(p_dense||p_pruned)/d h_pruned via the frozen pruned suffix. The default
KL objective uses full output vocabulary on four positions, choice mode uses
the original A/B/C/D subset at the final prompt position. For an orthogonal
projector P=UU^T of rank k, correction -Pe predicts first-order KL gain g^T P e.

M = mean[(e g^T + g e^T)/2].
The rank-k projector onto the leading eigenvectors maximizes tr(P M), the
mean predicted first-order gain among fixed-rank orthogonal projectors.
Unlike the PSD Fisher/gradient second moment, M may be indefinite: correction
along some directions can predict a negative gain. The top-k rule is a
local linear approximation, not a guarantee of actual gain. Gradients
are measured at the original pruned state. For full-vocab calibration, the
loss is the sum over selected prediction positions; the hidden gradients
at selected positions can include contributions from later selected positions.
The optimality statement is for applying -Pe at those sampled positions
under that local approximation; deploying at all positions is an empirical
extension, not covered by the statement.

Selection controls, all rank k:
- signed: largest signed eigenvalues of M;
- adverse (diagnostic only): smallest eigenvalues of M;
- error_pca: top uncentered pruning-error second moment;
- gradient_pca: top uncentered KL-repair-gradient second moment;
- fisher_pca: top score-gradient second moment, one independent categorical
  model-output sample per selected position, same pruned suffix. This is
  a noisy Monte Carlo Fisher approximation, not an exact eigendecomposition
  of the activation Fisher;
- random: seeded orthonormal directions.

## A. Two oracle diagnostics (teacher-assisted, NOT deployable)

Only modify the last context token at one block, leave everything else of the
pruned network intact. For each original pruned error e, let v_U=Pe/||Pe||.

1. equal_shift_U: h'=h_dense + ||e|| v_U, i.e. same dense-relative L2 error
   as natural pruning but differing orientation. These are deliberately
   artificial activation edits; later layer shifts are not controlled.
2. equal_correction_U: h'=h_pruned - 0.25||e|| v_U, i.e. same intervention L2
   budget for every direction. A reverse-signed control adds the signed
   projection instead. Final distance to dense is NOT controlled in this
   second experiment.

Natural pruned and a dense-anchor patch provide context. Both tests require
teacher hidden states at test time. Do not report their accuracy as an
implementable recovery method. We record the *realized* BF16 vector norms,
local NMSE, output and choice KL, and paired accuracy. If radius mismatch
is appreciable, treat the norm matching as failed; no guarantee of natural
on-manifold activations or causal equivalence across layers is claimed.

## B. Student-only learned repair

For each basis U, fit centered ridge regression from pruned hidden state
to -e U. At inference use the frozen low-rank affine residual correction
h' = h + s[(h-mean)W+b]U^T; the model does not use dense activations, test
labels or any teacher at deployment. Delta norm is clipped to 25% of
current hidden norm to limit extrapolation. Apply to every token at the
single fixed block, including generation/continuation tokens; calibration
covers four sampled positions per prompt (choice mode only the last).
All five arms have the same rank, ridge coefficient, scale grid
[0,0.25,0.5,1,1.5], clipping rule, calibration and validation splits.
Select each arm's scale by validation KL only, independently from test.
A selected zero scale means no validation improvement. Compare against
the existing pruned, standard FT and diagonal-Fisher FT. Equal-rank
controls are the fair main comparison; learned repair corrections do not
have equal norms, and this is not a compute-matched LoRA comparison.
The plug-in rank-16 map adds about 2*d*k parameters plus centering/bias
and per-token compute; actual throughput needs separate measurement.

## Output and packaging

- fit_audit.json: signed eigenvalues, predicted gains, error energy, fit RMS.
- oracle_comparison.csv, oracle_questions.csv, oracle_paired_accuracy.csv:
  matched-shift and matched-correction diagnostics, separate from repair.
- validation_scales.csv, scales.json: scale selection on validation only.
- repair_comparison.csv, repair_paired_accuracy.csv, repair_paired_ppl.csv
  (PPL only for --ood), and per-arm question, window and layer metrics.
- fit.npz: small fitted maps + bases (retain on Pod; not required for analysis).

```bash
cd /workspace
tar --exclude='fit.npz' -czf directional_repair_analysis.tar.gz \
  directional_repair_run directional_repair.log
```

Prior related work (overlap must be acknowledged):
- Ding et al., Grounding Representation Similarity Through Statistical Testing,
  NeurIPS 2021: https://proceedings.neurips.cc/paper_files/paper/2021/hash/0c0bf917c7942b5a08df71f9da626f97-Abstract.html
- Miyato et al., Virtual Adversarial Training: https://arxiv.org/abs/1704.03976
- Feng et al., RestoreLCC, NeurIPS 2025: https://arxiv.org/abs/2510.21834
- Thrash et al., Output-aware Residual Stream Pruning, 2026 preprint:
  https://arxiv.org/abs/2609.35579
- Bahri et al., SHIFT-LLM, 2026 preprint: https://arxiv.org/abs/2608.25068

The proposed distinction is signed, paired error-gradient moments at the
already-pruned model, plus actual norm-matched causal diagnostics and
comparisons with error-only and sensitivity-only subspaces. Ridge,
activation editing and Fisher subspaces individually are existing ideas.
A single seed and reused test benchmarks are exploratory; confirm on new
held-out splits/models/ratios/seeds. No claim of novelty, transfer, or
statistically significant superiority before those checks.

Local validation: Python syntax checks and CPU synthetic linear algebra tests.
Full GPU integration requires running on the Pod.
