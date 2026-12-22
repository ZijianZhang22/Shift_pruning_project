# Representation Shift in LLM Pruning and Recovery

How does structural pruning change an LLM's internal representations, and does reducing representation shift help recover its capabilities? We study this question on **Qwen2.5-1.5B** and **Qwen3-8B-Base**, using matched pruning budgets and recovery settings.

## Experiments

- **Pruning:** Group Taylor, Gate Taylor, and shift-aware pruning (SAP-MSE, SAP-PCA, SAP-Fisher).
- **Recovery:** standard LoRA fine-tuning and MSE-, PCA-, or Fisher-constrained recovery. The focused comparison uses Group Taylor and SAP-Fisher with no recovery, standard FT, or Fisher FT.
- **Evaluation:** MMLU for pruning calibration and recovery; held-out MMLU (600 questions), HellaSwag, PIQA, and WikiText-2 perplexity for evaluation.
- **Diagnostics:** hidden-state shift, task overlap, Fisher weighting, layer selection, and LoRA scaling.

## Main results

Approximately 20% of intermediate FFN channels are removed in each model (20.00% and 19.79%, respectively). Accuracy is reported in percent; HellaSwag and PIQA use normalized accuracy.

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

Bold marks the best pruned MMLU accuracy and perplexity per model. The 1.5B dense and Group Taylor rows are reused from earlier matched runs.

![Cross-model benchmark results](results/figures/Fig6_cross_model_performance.png)

**Key observations:**
- SAP-Fisher produces lower perplexity than Group Taylor under matched recovery settings in both models.
- Fisher FT reduces MMLU representation shift after SAP-Fisher pruning, but does not improve MMLU accuracy relative to standard FT. Recovery gains on held-out tasks are small and inconsistent.

These are single-seed results, not evidence of a universal improvement or a controlled scaling trend.

## Method

SAP-Fisher combines normalized per-layer Taylor and squared activation-gradient ranks to select retained FFN channels. Fisher FT adds a diagonal-Fisher-weighted hidden-state error at four selected layers. The recovery objective is:

$$
\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+0.25\mathcal{L}_{\mathrm{KD}}+\lambda\mathcal{L}_{\mathrm{shift}}
$$

Standard FT uses a shift weight of 0; Fisher FT uses 0.1 in the focused comparison. See the [reproducibility guide](docs/REPRODUCIBILITY.md) for exact settings.

## Quick start

Use a BF16-capable CUDA environment and separate Python environments for each model.

```bash
git clone https://github.com/ZijianZhang22/Shift_pruning_project.git
cd Shift_pruning_project
```

**Qwen2.5-1.5B**

```bash
python -m pip install -r ood_fisher/requirements.txt
python -u ood_factorial/focused.py --model qwen15 --out /workspace/focused_qwen15
```

**Qwen3-8B-Base**

```bash
python -m pip install -r ood_factorial/requirements-large.txt
python -u ood_factorial/focused.py --model qwen8 --out /workspace/focused_qwen8 --gradient-checkpointing
```

For reproducible revisions, baseline runs, task overlap diagnostics and other experiment commands, follow the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Repository guide

| Location | Contents |
| --- | --- |
| [Experiment index](docs/EXPERIMENTS.md) | All experiment groups and entry points |
| [Reproducibility](docs/REPRODUCIBILITY.md) | Data, model revisions, hyperparameters and run commands |
| [Results](results/README.md) | Tables, figures, diagnostics and configurations |
| [Full results report](results/reports/CrossBenchmark_Pruning_Recovery_Report_v2.pdf) | Cross-benchmark experiment report (PDF) |
| [ood_factorial/](ood_factorial/) | Focused cross-model comparisons and task overlap |
| [ood_fisher/](ood_fisher/) | Original out-of-domain Fisher experiments |

Original experiment paths are preserved. Model weights and large tensor caches are not committed.
