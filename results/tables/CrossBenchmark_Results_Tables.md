# Cross-benchmark pruning & recovery — results summary

**Model:** Qwen2.5-1.5B; structural Group Taylor pruning, 20% of FFN intermediate channels (8,960 → 7,168 per layer; not 20% of total parameters). All recovery arms use the same MMLU pruning / recovery inputs and mask. Standard FT = LoRA recovery with the original task CE + choice KD objective, not full-parameter fine-tuning. Fisher arms add a Fisher-weighted hidden-state shift constraint. Original layers: 6, 13, 20, 26 (0-indexed); shallow: 0, 2, 4, 6; deep: 21, 23, 25, 27. The LM Fisher variant retains MMLU recovery but estimates Fisher weights on WikiText training text with next-token CE.

**Evaluation:** MMLU 600; HellaSwag 1,000; PIQA 1,838; WikiText-2 299,077 predicted tokens. HellaSwag and PIQA use length-normalized accuracy; WikiText-2 reports perplexity (lower is better). OOD shifts use 256 probes/task; MMLU shifts use 600 probes. All performance comparisons below are held-out evaluations with matched inputs; the LM Fisher calibration is language-model data, not strictly MMLU-only in all respects. Results from one training seed only.

## 1. Absolute benchmark performance
| Method / comparison | MMLU (%) | HellaSwag norm (%) | PIQA norm (%) | WikiText-2 PPL |
| --- | --- | --- | --- | --- |
| Dense | 58.83 | 69.00 | 75.90 | 8.84 |
| Pruned | 47.83 | 56.70 | 67.52 | 17.77 |
| Standard FT | 53.17 | 57.10 | 68.34 | 17.55 |
| Task Fisher (0.01) | 54.17 | 56.80 | 68.39 | 17.58 |
| Task Fisher (0.1) | 54.17 | 57.40 | 68.01 | 17.62 |
| Task Fisher (1.0) | 53.50 | 57.10 | 68.23 | 17.63 |
| LM Fisher (0.1) | 54.33 | 56.90 | 68.17 | 17.67 |
| Shallow Fisher (0.1) | 53.67 | 57.20 | 68.06 | 17.59 |
| Deep Fisher (0.1) | 55.00 | 57.00 | 68.01 | 17.62 |

## 2. Fraction of dense→pruned performance gap recovered (%)

For each metric, 100 × (recovered − pruned)/(dense − pruned). This is dimensionless; PPL gap is on the PPL scale (not NLL).

| Method / comparison | MMLU | HellaSwag | PIQA | WikiText-2 |
| --- | --- | --- | --- | --- |
| Standard FT | 48.48 | 3.25 | 9.74 | 2.47 |
| Task Fisher (0.01) | 57.58 | 0.81 | 10.39 | 2.14 |
| Task Fisher (0.1) | 57.58 | 5.69 | 5.84 | 1.68 |
| Task Fisher (1.0) | 51.52 | 3.25 | 8.44 | 1.64 |
| LM Fisher (0.1) | 59.09 | 1.63 | 7.79 | 1.17 |
| Shallow Fisher (0.1) | 53.03 | 4.07 | 6.49 | 2.03 |
| Deep Fisher (0.1) | 65.15 | 2.44 | 5.84 | 1.67 |

## 3. All-layer NMSE (lower is better)

| Method / comparison | MMLU | HellaSwag | PIQA | WikiText-2 |
| --- | --- | --- | --- | --- |
| Dense | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Pruned | 0.04782 | 0.07619 | 0.10926 | 0.15000 |
| Standard FT | 0.12915 | 0.07856 | 0.12494 | 0.15192 |
| Task Fisher (0.01) | 0.10718 | 0.07853 | 0.11415 | 0.15129 |
| Task Fisher (0.1) | 0.06625 | 0.07635 | 0.10705 | 0.15093 |
| Task Fisher (1.0) | 0.03999 | 0.07585 | 0.10512 | 0.15056 |
| LM Fisher (0.1) | 0.06518 | 0.08148 | 0.10911 | 0.15178 |
| Shallow Fisher (0.1) | 0.10289 | 0.07890 | 0.10938 | 0.15063 |
| Deep Fisher (0.1) | 0.06755 | 0.07691 | 0.11045 | 0.15125 |

### Performance change versus standard FT (higher is better)

| Method / comparison | MMLU (pp) | HellaSwag (pp) | PIQA (pp) | PPL improvement (%) |
| --- | --- | --- | --- | --- |
| Task Fisher (0.01) | 1.00 | -0.30 | 0.05 | -0.17 |
| Task Fisher (0.1) | 1.00 | 0.30 | -0.33 | -0.40 |
| Task Fisher (1.0) | 0.33 | 0.00 | -0.11 | -0.43 |
| LM Fisher (0.1) | 1.17 | -0.20 | -0.16 | -0.66 |
| Shallow Fisher (0.1) | 0.50 | 0.10 | -0.27 | -0.23 |
| Deep Fisher (0.1) | 1.83 | -0.10 | -0.33 | -0.41 |

### Relative NMSE reduction versus standard FT (%)

| Method / comparison | MMLU | HellaSwag | PIQA | WikiText-2 |
| --- | --- | --- | --- | --- |
| Task Fisher (0.01) | 17.01 | 0.03 | 8.64 | 0.42 |
| Task Fisher (0.1) | 48.70 | 2.81 | 14.31 | 0.65 |
| Task Fisher (1.0) | 69.03 | 3.45 | 15.86 | 0.89 |
| LM Fisher (0.1) | 49.54 | -3.72 | 12.67 | 0.09 |
| Shallow Fisher (0.1) | 20.34 | -0.43 | 12.45 | 0.85 |
| Deep Fisher (0.1) | 47.70 | 2.10 | 11.60 | 0.44 |

## 4. LoRA adapter scale sweep (no retraining)

| Method / comparison | MMLU (%) | HellaSwag norm (%) | PIQA norm (%) | WikiText-2 PPL |
| --- | --- | --- | --- | --- |
| standard_ft / 0.0 | 47.833 | 56.700 | 67.519 | 17.772 |
| standard_ft / 0.25 | 52.167 | 57.100 | 67.628 | 17.659 |
| standard_ft / 0.5 | 54.500 | 56.800 | 68.063 | 17.577 |
| standard_ft / 0.75 | 54.000 | 56.700 | 68.390 | 17.541 |
| standard_ft / 1.0 | 53.167 | 57.100 | 68.335 | 17.552 |
| fisher_ft / 0.0 | 47.833 | 56.700 | 67.519 | 17.772 |
| fisher_ft / 0.25 | 51.333 | 57.200 | 67.954 | 17.688 |
| fisher_ft / 0.5 | 53.667 | 56.900 | 68.009 | 17.626 |
| fisher_ft / 0.75 | 54.333 | 57.000 | 67.845 | 17.603 |
| fisher_ft / 1.0 | 54.167 | 57.400 | 68.009 | 17.622 |

| Method / comparison | MMLU NMSE | HellaSwag NMSE | PIQA NMSE | WikiText-2 NMSE |
| --- | --- | --- | --- | --- |
| standard_ft / 0.0 | 0.04782 | 0.07619 | 0.10926 | 0.15000 |
| standard_ft / 0.25 | 0.06011 | 0.07529 | 0.10983 | 0.14944 |
| standard_ft / 0.5 | 0.07997 | 0.07543 | 0.11275 | 0.14957 |
| standard_ft / 0.75 | 0.10484 | 0.07653 | 0.11769 | 0.15043 |
| standard_ft / 1.0 | 0.12915 | 0.07856 | 0.12494 | 0.15192 |
| fisher_ft / 0.0 | 0.04782 | 0.07619 | 0.10926 | 0.15000 |
| fisher_ft / 0.25 | 0.04721 | 0.07509 | 0.10761 | 0.14945 |
| fisher_ft / 0.5 | 0.05146 | 0.07471 | 0.10655 | 0.14932 |
| fisher_ft / 0.75 | 0.05829 | 0.07516 | 0.10645 | 0.14986 |
| fisher_ft / 1.0 | 0.06625 | 0.07635 | 0.10705 | 0.15093 |

## 5. Cross-task gradient geometry (28-layer means)

| Method / comparison | fisher_cosine | fisher_spearman | gradient_subspace_overlap | mean_gradient_cosine | fisher_top10_jaccard |
| --- | --- | --- | --- | --- | --- |
| hellaswag | 0.873 | 0.594 | 0.384 | 0.547 | 0.292 |
| piqa | 0.746 | 0.413 | 0.245 | 0.425 | 0.182 |
| wikitext | 0.783 | 0.156 | 0.033 | 0.050 | 0.091 |

## 6. Paired benchmark inference: Fisher arms vs standard FT

Paired accuracy difference in percentage points, 95% bootstrap interval and unadjusted exact McNemar p-value (fixed test examples, not training-seed variability).

| Method / comparison | n | gain_pp | ci_low | ci_high | mcnemar_p |
| --- | --- | --- | --- | --- | --- |
| Task Fisher (0.01) / mmlu | 600.000 | 1.000 | -1.167 | 3.167 | 0.451 |
| Task Fisher (0.01) / hellaswag | 1000.000 | -0.300 | -1.000 | 0.300 | 0.549 |
| Task Fisher (0.01) / piqa | 1838.000 | 0.054 | -0.598 | 0.707 | 1.000 |
| Task Fisher (0.1) / mmlu | 600.000 | 1.000 | -1.167 | 3.167 | 0.461 |
| Task Fisher (0.1) / hellaswag | 1000.000 | 0.300 | -0.300 | 1.000 | 0.549 |
| Task Fisher (0.1) / piqa | 1838.000 | -0.326 | -0.925 | 0.272 | 0.377 |
| Task Fisher (1.0) / mmlu | 600.000 | 0.333 | -2.333 | 2.833 | 0.901 |
| Task Fisher (1.0) / hellaswag | 1000.000 | 0.000 | -0.700 | 0.700 | 1.000 |
| Task Fisher (1.0) / piqa | 1838.000 | -0.109 | -0.762 | 0.544 | 0.871 |
| LM Fisher (0.1) / mmlu | 600.000 | 1.167 | -1.167 | 3.333 | 0.401 |
| LM Fisher (0.1) / hellaswag | 1000.000 | -0.200 | -0.900 | 0.500 | 0.791 |
| LM Fisher (0.1) / piqa | 1838.000 | -0.163 | -0.762 | 0.435 | 0.720 |
| Shallow Fisher (0.1) / mmlu | 600.000 | 0.500 | -1.667 | 2.667 | 0.766 |
| Shallow Fisher (0.1) / hellaswag | 1000.000 | 0.100 | -0.600 | 0.800 | 1.000 |
| Shallow Fisher (0.1) / piqa | 1838.000 | -0.272 | -0.816 | 0.326 | 0.473 |
| Deep Fisher (0.1) / mmlu | 600.000 | 1.833 | -0.500 | 4.167 | 0.177 |
| Deep Fisher (0.1) / hellaswag | 1000.000 | -0.100 | -0.700 | 0.500 | 1.000 |
| Deep Fisher (0.1) / piqa | 1838.000 | -0.326 | -0.979 | 0.272 | 0.405 |

PPL relative change (%) versus standard FT, block-bootstrap 95% interval. Positive change means worse PPL.

| Method / comparison | ppl_relative_change_pct | ci_low_pct | ci_high_pct |
| --- | --- | --- | --- |
| Task Fisher (0.01) | 0.168 | 0.068 | 0.275 |
| Task Fisher (0.1) | 0.404 | 0.314 | 0.504 |
| Task Fisher (1.0) | 0.425 | 0.337 | 0.515 |
| LM Fisher (0.1) | 0.665 | 0.536 | 0.807 |
| Shallow Fisher (0.1) | 0.227 | 0.133 | 0.321 |
| Deep Fisher (0.1) | 0.410 | 0.313 | 0.512 |

## 7. Preliminary separate functional-repair run

From the pasted console log only; no complete MMLU accuracy or paired statistics. Most selected scales are 0 (no correction). The last protected branch lacks its evaluation output in the supplied text. Do not combine these with the confirmed Fisher experiment.

| Method / comparison | Selected scale | HellaSwag norm (%) | PIQA norm (%) | PPL |
| --- | --- | --- | --- | --- |
| Signed ridge | 0.000 | 56.700 | 67.519 | 17.772 |
| First order | 1.500 | 57.300 | 67.682 | 17.770 |
| Separable | 0.000 | 56.700 | 67.519 | 17.772 |
| Tokenwise | 0.000 | 56.700 | 67.519 | 17.772 |
| Joint | 0.000 | 56.700 | 67.519 | 17.772 |
| Joint refined | 0.000 | 56.700 | 67.519 | 17.772 |
| Joint guarded | 0.000 | 56.700 | 67.519 | 17.772 |
| Mixed | 0.000 | 56.700 | 67.519 | 17.772 |
| Protected | 0.000 | not logged | not logged | not logged |

## 8. Interpretation and limitations

- Pruning induces large performance loss in all four evaluations; recovery is considerably stronger on MMLU than other benchmarks. It does not restore dense-model general capability.
- Increasing λ from 0 to 1 progressively reduces MMLU NMSE by approximately 69%, but the MMLU accuracy remains close to standard FT and improvements on held-out benchmarks are small.
- Across Fisher variants, the paired accuracy confidence intervals versus standard FT do not establish a robust improvement in the primary metrics. PPL is slightly worse than standard FT for all tested Fisher variants, conditional on these checkpoints and test corpus.
- Neither LM Fisher nor shallow/deep constraints reliably repair broad OOD performance in this setting. Lower LoRA scaling can reduce MMLU shift and sometimes improve MMLU accuracy, but the scale sweep is exploratory.
- Gradient overlap differs across objectives and layers; it is consistent with task dependence but does not identify a causal mechanism. WikiText uses next-token CE, unlike the choice-answer objectives for the three MC benchmarks.
- Single-seed study. Bootstrap intervals measure variability over fixed test samples/windows, not reproducibility over seeds. Multiple variants were examined, with no multiple-comparison adjustment. Do not choose a test-optimal variant and report it as confirmatory performance.
- No completed full pruning × recovery factorial OOD or cross-model Qwen 8B/Llama results were present in the four result archives. They are not fabricated or included.

## Source archive provenance

- ood_fisher_analysis.tar.gz → ood_fisher_run/ood/comparison.csv; paired_accuracy.csv; per-layer shifts
- ood_fisher_sweep_analysis.tar.gz → ood_fisher_sweep_run/ood/comparison.csv; paired_accuracy.csv; paired_ppl.csv
- ood_fisher_diagnostics_analysis.tar.gz → ood_fisher_diagnostics_run/scales/scale_comparison.csv; gradients/gradient_similarity_summary.csv
- ood_fisher_final_analysis.tar.gz → ood_lm_fisher_run/ood/comparison.csv; ood_layer_fisher_run/ood/comparison.csv; paired_accuracy.csv; paired_ppl.csv
- Pasted text(20261219-195713).txt (partial log; preliminary appendix only)

The redundant dense/pruned/standard/Fisher rows in source comparison files were checked and matched numerically. Figures are exported as 220-DPI PNG and vector PDF.
