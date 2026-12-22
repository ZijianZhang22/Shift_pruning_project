# Representation Shift in LLM Pruning and Recovery

A controlled empirical study of how structural pruning and post-pruning recovery change a language model's internal representations, in-domain accuracy, and held-out task performance.

The central question is whether reducing the magnitude of representation shift actually helps preserve model capabilities. We separate **the pruning criterion** from **the recovery objective**, and evaluate both under matched data and pruning budgets. The main completed cross-model comparison uses **Qwen2.5-1.5B** and **Qwen3-8B-Base**.

## Overview

| Stage | What is compared |
| --- | --- |
| Pruning | Group Taylor, Gate Taylor, shift-aware rank-fusion criteria (SAP-MSE, SAP-PCA, SAP-Fisher) |
| Recovery | Standard LoRA recovery versus MSE-, PCA-, or Fisher-weighted representation constraints |
| Diagnostics | Hidden-state shift, subspace overlap, gradient similarity, Fisher weight and layer ablations, and adapter scaling |
| Evaluation | MMLU accuracy, HellaSwag and PIQA normalized accuracy, WikiText-2 perplexity |

The current focused experiment compares Group Taylor and SAP-Fisher, each with no recovery, standard recovery, and Fisher-constrained recovery. MMLU is used for pruning calibration and recovery; HellaSwag, PIQA, and WikiText-2 are held-out evaluation tasks in this experiment.

**Scope:** this is a research repository, not a production compression library. The broader factorial runner supports Llama and additional objective combinations, but the confirmed cross-benchmark results here are for the two Qwen checkpoints. Single-seed findings are preliminary.

## Results at a glance

Matched FFN pruning budget: 20.00% for Qwen2.5-1.5B and 19.79% for Qwen3-8B-Base. This refers to intermediate FFN channels, not total model parameters.

| Model | Pruner | Recovery | MMLU ↑ | HellaSwag ↑ | PIQA ↑ | WikiText PPL ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | Dense | — | 58.83 | 69.00 | 75.90 | 8.84 |
| | Group Taylor | None | 47.83 | 56.70 | 67.52 | 17.77 |
| | Group Taylor | Standard | 53.17 | 57.10 | 68.34 | 17.55 |
| | Group Taylor | Fisher | 54.17 | 57.40 | 68.01 | 17.62 |
| | SAP-Fisher | None | 51.17 | 55.80 | 68.55 | 17.24 |
| | SAP-Fisher | Standard | **56.17** | 56.90 | 68.61 | **16.97** |
| | SAP-Fisher | Fisher | 55.67 | 56.50 | 67.90 | 17.06 |
| Qwen3-8B-Base | Dense | — | 75.50 | 79.80 | 79.60 | 6.70 |
| | Group Taylor | None | 64.17 | 66.40 | 75.79 | 10.85 |
| | Group Taylor | Standard | 67.67 | 66.60 | 75.68 | 10.74 |
| | Group Taylor | Fisher | 68.17 | 67.20 | 75.73 | 10.78 |
| | SAP-Fisher | None | 65.67 | 66.70 | 75.68 | 10.55 |
| | SAP-Fisher | Standard | **72.33** | 66.70 | 75.63 | **10.45** |
| | SAP-Fisher | Fisher | 68.33 | 66.70 | 75.46 | 10.48 |

Accuracy columns are percentages. Bold highlights the best pruned MMLU accuracy and PPL within each model. Comparisons use a matched budget and semantic evaluation samples; compare relative PPL changes **within** each model. The 1.5B dense and Group Taylor rows are historical matched results reused by the focused runner, not new full evaluations.

![Cross-model results on four benchmarks](results/figures/Fig6_cross_model_performance.png)

At these checkpoints, SAP-Fisher lowers perplexity by approximately 2.7–3.3% relative to Group Taylor under the same recovery strategy in both models. Meanwhile, Fisher recovery reduces MMLU hidden-state NMSE relative to standard recovery by 54.46% (1.5B) and 62.31% (8B) after SAP-Fisher pruning, without improving MMLU accuracy. The 8B accuracy difference is −4.00 percentage points. Neither result establishes a universal advantage, and HellaSwag/PIQA gains are not consistent.

For detailed numerical results and plots, see the [results index](results/README.md) and [experiment index](docs/EXPERIMENTS.md).

## Repository structure

The original experiment paths are intentionally preserved for reproducibility. The documentation and result summaries are separated from executable experiments.

```text
Shift_pruning_project/
├── README.md
├── docs/
│   ├── EXPERIMENTS.md                 # experiment IDs, status and entry points
│   └── REPRODUCIBILITY.md             # exact protocol, dependencies and workflows
├── results/
│   ├── README.md                     # results and provenance index
│   ├── configs/                      # reported run configurations
│   ├── tables/                       # benchmark / shift summary data
│   ├── diagnostics/                  # paired tests and task overlap
│   ├── figures/                      # report figures
│   └── reports/                      # archived analysis report
│
├── fresh_inputs.json.gz              # locked Fresh400 inputs and original masks
├── fresh_data_lock.json               # dataset/sample/checkpoint hashes
├── prepare_fresh.py                  # original calibration / mask generation
├── restore_fresh_data.py             # recover locked semantic MMLU data
├── prepare_repo_matched.py           # Torch-Pruning Group Taylor mask
├── run_recovery.py                   # original MMLU recovery engine
├── run_all.sh                        # original generic runner (explicit input required)
├── run_cross400.sh                   # original cross-objective evaluation
├── run_repo_matched.sh               # matched Group Taylor baseline
├── requirements.txt                  # original environment
│
├── ood_fisher/                        # E1: original OOD recovery study
├── ood_fisher_sweep/                  # E2: Fisher weight sweep
├── ood_lm_fisher/                     # E2: next-token Fisher source
├── ood_layer_fisher/                  # E2: layer-selection ablation
├── ood_fisher_diagnostics/            # E3–E4: adapter scale and gradient geometry
├── directional_repair/                # standalone directional / oracle experiments
├── functional_repair/                 # E5: experimental train-free repair
└── ood_factorial/                     # E6–E7: cross-model experiments
    ├── focused.py                    # recommended 2×2 focused study
    ├── task_overlap.py               # PCA and gradient diagnostics
    ├── run.py                        # broader configurable factorial
    ├── data.py                       # pinned data protocol
    ├── pruning.py                    # pruning scores and masks
    ├── metrics.py                    # shift metrics
    ├── historical_qwen15_gradients.csv
    ├── combine.py                    # merge broader factorial results
    ├── run.sh
    ├── README.md
    └── requirements-large.txt
```

## Method

### Structural pruning

Each SwiGLU FFN is pruned by removing coupled channels from the gate and up projections and corresponding input channels from the down projection. All compared pruners preserve the same number of intermediate channels within a model.

Group Taylor uses Torch-Pruning's coupled group importance. Gate Taylor uses the first-order activation–gradient contribution. SAP-Fisher combines two per-layer channel ranks:

$$
s_{\mathrm{SAP-Fisher}}(j)=\mathrm{rank}(t_j)+\mathrm{rank}(f_j)
$$

$$
t_j=\sum_i\left|\sum_{b,q}a_{i,b,q,j}g_{i,b,q,j}\right|
$$

$$
f_j=\sum_{i,b,q}(a_{i,b,q,j}g_{i,b,q,j})^2
$$

Here ranks are normalized within each layer, $a$ is the FFN intermediate activation, and $g$ is its gradient with respect to the MMLU four-choice cross-entropy. The highest-ranked channels are retained. SAP-MSE and SAP-PCA replace the second rank with activation-energy-weighted down-projection energy or its leading weight-space directions.

### Post-pruning recovery

Standard recovery trains LoRA adapters on MMLU with a choice-level CE and distillation objective. Fisher recovery adds the normalized diagonal-Fisher-weighted hidden-state error:

$$
\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+0.25\mathcal{L}_{\mathrm{KD}}+\lambda\mathcal{L}_{\mathrm{shift}}
$$

The choice-level KD temperature is $T=2$. The shift weight is $\lambda=0$ for standard recovery and $\lambda=0.1$ for Fisher recovery.

The Fisher weights are mean squared gradients of the dense teacher's MMLU choice CE with respect to the final prompt-token hidden states, estimated from the first 128 recovery-training samples and normalized per layer. The weighted squared teacher–student error is normalized by teacher energy, then averaged over four selected layers. Recovery uses 400 optimizer steps with two examples per step, a 1,024-example training pool, LoRA rank 16 and alpha 32.

**SAP-Fisher pruning and Fisher FT are separate interventions:** the former scores FFN channels before pruning; the latter regularizes hidden-state change during adapter training.

### Evaluation and diagnostics

| Dataset | Evaluation | Role in focused experiment |
| --- | --- | --- |
| MMLU | 600 held-out questions from six subjects; four-choice accuracy | In-domain test; separate auxiliary train/validation |
| HellaSwag | 1,000 validation examples; normalized likelihood choice accuracy | Held-out transfer |
| PIQA | 1,838 validation examples; normalized likelihood choice accuracy | Held-out transfer |
| WikiText-2 raw | Test corpus; next-token PPL (context 1,024, stride 512) | Held-out language modeling |

Hidden shifts are measured relative to each model's dense checkpoint using mean layer NMSE, 1−CKA, biased MMD², principal-angle distance, and output KL. E7 separately measures centered hidden-state PCA overlap and gradient-subspace overlap. See [reproducibility notes](docs/REPRODUCIBILITY.md) for the exact protocols and caveats.

## Quick start

The completed main study is the focused experiment, not the much more expensive full factorial. Run commands from the repository root on a BF16-capable CUDA environment with sufficient VRAM and disk. Use separate Python environments for the original and larger checkpoints.

```bash
git clone https://github.com/ZijianZhang22/Shift_pruning_project.git
cd Shift_pruning_project
# Check out the code revision used for the reported focused runs (optional):
git checkout 7795af7e0da4cfb3dce915b9e31c3221586d8c28
# This historical commit predates the later documentation layout.
```

**Qwen2.5-1.5B**

```bash
python -m pip install -r ood_fisher/requirements.txt
python -u ood_factorial/focused.py --model qwen15 --out /workspace/focused_qwen15
python -u ood_factorial/task_overlap.py --run-dir /workspace/focused_qwen15
```

**Qwen3-8B-Base** (separate environment; gradient checkpointing)

```bash
python -m pip install -r ood_factorial/requirements-large.txt
python -u ood_factorial/focused.py --model qwen8 --out /workspace/focused_qwen8 --gradient-checkpointing
python -u ood_factorial/task_overlap.py --run-dir /workspace/focused_qwen8
```

The original matched-baseline and isolated Fisher experiments have their own [entry points](docs/EXPERIMENTS.md). Do not overwrite an existing run with different settings. The full factorial command is optional and is **not** required to reproduce the focused table.

## Outputs and reproducibility

The focused runner saves config and data manifests, masks, adapter weights, training histories, per-question and per-window evaluations, layer-wise shift measurements, and comparison CSVs. For 1.5B, use `comparison_with_historical.csv`; for 8B, use `comparison.csv`. The task-overlap script consumes the dense reference cache generated during evaluation.

Model weights, adapter weights and large tensor caches are not included in the summary results. Follow [reproducibility instructions](docs/REPRODUCIBILITY.md) for revision locks, resume behavior, and compact archiving.

## Limitations

- The confirmed comparisons use one seed and two different Qwen generations/sizes; this is not a controlled scaling study or cross-family validation.
- Paired test-item and window-bootstrap intervals quantify fixed-checkpoint uncertainty, not training-seed variability. Reported p-values are unadjusted.
- The evaluation protocol is locally implemented and not guaranteed identical to published benchmark leaderboards.
- Shift magnitude and capability retention are not interchangeable. Task-overlap diagnostics are descriptive and do not establish causality.
- LM-Fisher and layer-specific ablations have distinct calibration definitions. Directional and functional repair are exploratory; incomplete logs are not confirmed benchmark results.

## Related documentation

- [Experiment index](docs/EXPERIMENTS.md)
- [Reproducibility and run commands](docs/REPRODUCIBILITY.md)
- [Results, figures, and archival provenance](results/README.md)
