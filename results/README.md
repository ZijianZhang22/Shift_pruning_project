# Results and evidence

This folder contains compact results for the completed cross-benchmark experiments, with retained run configurations and statistically qualified comparisons. All numeric values were exported from the collected experiment archives, not transcribed from plots.

- [Cross-benchmark report (PDF)](reports/CrossBenchmark_Pruning_Recovery_Report_v2.pdf): experiments E1–E7, tables and figures.
- [Focused comparison: performance and NMSE](tables/focused_cross_model_performance_and_nmse.csv): 14 reported model states.
- [Focused comparison: all recorded metrics](tables/focused_cross_model_all_metrics.csv).
- [Original 1.5B results tables](tables/CrossBenchmark_Results_Tables.md) and [numeric data](tables/CrossBenchmark_Numeric_Data.json).

## Experiment-to-figure map

| Experiment | Figure / data |
| --- | --- |
| E1 — Original recovery | [Fig. 1: benchmark performance](figures/Fig1_Original_Recovery.png); [summary table](figures/Table1_CrossBenchmark_Performance.png) |
| E2 — Fisher weight, LM and layer ablations | [Fig. 2: shift and performance change](figures/Fig2_Performance_vs_Shift.png); [Fig. 3: weight sweep](figures/Fig3_Fisher_Lambda_Sweep.png); original numeric tables |
| E3 — LoRA scale | [Fig. 4: adapter scaling](figures/Fig4_LoRA_Scale_Sweep.png) |
| E4 — Task-gradient geometry | [Fig. 5: gradient/layer analysis](figures/Fig5_Gradient_and_Layer_Analysis.png) |
| E5 — Preliminary functional repair | Incomplete supplementary table in report; not included as a confirmed controlled benchmark |
| E6 — Focused pruning × recovery | [Fig. 6: performance](figures/Fig6_cross_model_performance.png); [Fig. 7: MMLU shift and performance](figures/Fig7_mmlu_shift.png); focused CSVs |
| E7 — Cross-task subspace overlap | [Fig. 8: task overlap](figures/Fig8_overlap_heatmaps.png); [Fig. 9: layer-wise profiles](figures/Fig9_layerwise_overlap.png) |

## Primary tables and diagnostic files

| File | Scope |
| --- | --- |
| [configs/qwen15_config.json](configs/qwen15_config.json) | 1.5B focused run settings |
| [configs/qwen8_config.json](configs/qwen8_config.json) | 8B focused run settings |
| [configs/qwen15_historical_baseline_provenance.json](configs/qwen15_historical_baseline_provenance.json) | 1.5B reused historical rows and provenance |
| [diagnostics/qwen15/paired_accuracy.csv](diagnostics/qwen15/paired_accuracy.csv) | Paired tests for newly evaluated SAP arms |
| [diagnostics/qwen15/paired_ppl.csv](diagnostics/qwen15/paired_ppl.csv) | Paired PPL changes for newly evaluated SAP arms |
| [diagnostics/qwen8/paired_accuracy.csv](diagnostics/qwen8/paired_accuracy.csv) | Paired accuracy tests for 8B |
| [diagnostics/qwen8/paired_ppl.csv](diagnostics/qwen8/paired_ppl.csv) | Paired PPL changes for 8B |
| [diagnostics/qwen15/task_overlap/](diagnostics/qwen15/task_overlap/) | 1.5B PCA/gradient layer tables, summary, constrained layers, split halves |
| [diagnostics/qwen8/task_overlap/](diagnostics/qwen8/task_overlap/) | 8B corresponding diagnostics and protocol |

Paired CSVs are original files from the focused runs. The 1.5B focused run reuses older dense and Group Taylor aggregate rows, so its local paired CSV does not supply all cross-pruner tests. Do not infer paired significance from the aggregated table.

## Original archive provenance

| ID | Archived experiment data (kept externally; not committed in this compact folder) |
| --- | --- |
| E1 | `ood_fisher_analysis.tar.gz` |
| E2a | `ood_fisher_sweep_analysis.tar.gz` |
| E2b/E2c | `ood_fisher_final_analysis.tar.gz` |
| E3/E4 | `ood_fisher_diagnostics_analysis.tar.gz` |
| E5 | Incomplete functional-repair log |
| E6/E7 | `qwen15_focused_analysis.tar.gz`, `qwen8_focused_analysis.tar.gz` |

The original six archives, raw per-question/window outputs, full configuration/mask records, scripts and logs are retained in the separate research archive. This folder excludes checkpoints, LoRA weights, large per-model tensor caches and raw manifests. Contact the project maintainers for archival data if needed. See the [reproducibility notes](../docs/REPRODUCIBILITY.md).

All results are single-seed, matched-checkpoint observations. CIs and unadjusted p-values are over test items/windows, not across training seeds.
