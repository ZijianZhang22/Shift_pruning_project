# Experiment index

This index separates **evaluated research results** from **implemented or exploratory workflows**. The E1–E7 labels match the cross-benchmark analysis report. The legacy initial MMLU experiments are listed as E0 for navigation only.

## Completed and exploratory experiments

| ID | Research question / comparison | Implementation and entry point | Status / result source |
| --- | --- | --- | --- |
| E0 | Original matched MMLU pruning/recovery, including cross-objective combinations | [run_recovery.py](../run_recovery.py), [run_cross400.sh](../run_cross400.sh), [run_repo_matched.sh](../run_repo_matched.sh) | Legacy experiment pipeline and locked inputs; coverage of every historical arm is not asserted here |
| E1 | Recover Group Taylor-pruned 1.5B with standard or MMLU Fisher FT; measure MMLU and OOD performance | [ood_fisher](../ood_fisher/README.md), `bash ood_fisher/run.sh` | Completed; `ood_fisher_analysis.tar.gz` |
| E2a | Vary Fisher loss weight (0.01, 0.1, 1.0; compare standard FT) | [ood_fisher_sweep](../ood_fisher_sweep/README.md) | Completed; `ood_fisher_sweep_analysis.tar.gz` |
| E2b | Change Fisher estimator from MMLU choice CE to WikiText next-token CE, keeping MMLU recovery | [ood_lm_fisher](../ood_lm_fisher/README.md) | Completed; `ood_fisher_final_analysis.tar.gz` |
| E2c | Constrain four shallow, uniformly spaced, or deep layers | [ood_layer_fisher](../ood_layer_fisher/README.md) | Shallow/deep completed; optional middle not confirmed; `ood_fisher_final_analysis.tar.gz` |
| E3 | Change LoRA adapter scale without additional training | [ood_fisher_diagnostics](../ood_fisher_diagnostics/README.md), `scale_scan.py` | Completed; `ood_fisher_diagnostics_analysis.tar.gz` |
| E4 | Compare task-gradient geometry, Fisher sensitivity, and layer-wise shift | [ood_fisher_diagnostics](../ood_fisher_diagnostics/README.md), `gradient_similarity.py` | Completed (1.5B); same diagnostics archive |
| E5 | Train-free / student-side functional repair and directional interventions | [functional_repair](../functional_repair/README.md), [directional_repair](../directional_repair/README.md) | Exploratory; functional-repair log incomplete, directional pipeline not claimed as a completed benchmark |
| E6 | Matched Group Taylor vs SAP-Fisher × standard FT vs Fisher FT, 1.5B and 8B | [focused.py](../ood_factorial/focused.py) | Completed, seven reported states/model; `qwen15_focused_analysis.tar.gz`, `qwen8_focused_analysis.tar.gz` |
| E7 | Hidden-state PCA overlap and gradient subspace overlap across tasks | [task_overlap.py](../ood_factorial/task_overlap.py) | Completed for both Qwen checkpoints; same focused archives |

The [full factorial runner](../ood_factorial/README.md) supports five pruning methods and four recovery objectives for Qwen and Llama checkpoints. Do not confuse this implementation's supported design with completed experiments. The confirmed E6 study uses two pruning methods and two recovery objectives, plus dense and pruning-only controls. No completed Llama or full-factorial OOD result is included in this release.

## Common experiment dependencies

```text
fresh_inputs.json.gz + fresh_data_lock.json
        |
        +-- Original MMLU masks and run_recovery.py
        |
        +-- Group Taylor calibration --> E1: ood_fisher
        |        |
        |        +-- E2a weight sweep
        |        +-- E2b LM Fisher source
        |        +-- E2c layer location
        |        +-- E3 adapter scale / E4 gradient analysis
        |        +-- E5 exploratory repair
        |
        +-- E6: ood_factorial/focused.py (separate model output dirs)
                 |
                 +-- dense reference cache --> E7: task_overlap.py
```

E2/E3/E4/E5 runners may require the original `/workspace/ood_fisher_run` inputs, completed adapters, evaluation manifests, and caches. Inspect each folder README before starting on a new machine. Aggregate CSVs alone cannot substitute for model weights. E6 is independent of a live old Pod: Qwen 1.5B uses historical baseline summary rows and the archived SAP-Fisher mask; Qwen 8B calibrates and evaluates its own masks and checkpoints.

## Where to look for results

- [Main results index](../results/README.md) — tables, figures, configuration, and archive source names.
- [Reproducibility](REPRODUCIBILITY.md) — the exact primary protocol and safe run/resume instructions.
- [Original factorial documentation](../ood_factorial/README.md) — extended model list, full pruning objective grid, use of checkpoint reuse, and custom-run options.

## Distinct uses of Fisher

| Term | Level | Purpose |
| --- | --- | --- |
| SAP-Fisher pruning | Intermediate FFN channel | Rank channels before structural pruning, using squared activation-gradient contribution and Taylor rank |
| Fisher FT | Residual hidden-state coordinate | Regularize teacher–student hidden-state error at four block outputs |
| LM Fisher | Residual hidden-state coordinate | Estimate regularizer weights from WikiText **train** next-token CE; recovery examples are still MMLU |
| Fisher / gradient similarity | Diagnostic | Compare task-sensitive directions; no new adapter training or pruning decisions in E7 |

These are different estimators/interventions. In particular, E6's training loss is MMLU-based, regardless of which of the two pruning criteria is used.
