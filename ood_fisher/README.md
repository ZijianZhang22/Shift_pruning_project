# Fisher recovery: cross-benchmark capability retention

This extension compares **exactly four models** on one fixed MMLU-calibrated Group Taylor mask:

| Arm | Pruning | Recovery |
|---|---|---|
| dense | none | none |
| pruned | official GroupTaylor | none |
| standard_ft | same mask | original MC CE + 0.25 choice KD |
| fisher_ft | same mask | original objective + 0.1 normalized diagonal-Fisher shift loss |

The original model revision, MMLU manifests (32 calibration, 1024 recovery pool, 128 validation, 600 test), 20% per-layer FFN channel removal (8960 to 7168; not 20% of all parameters), seed 42, LoRA r=16/alpha=32, 400 optimizer steps with two examples per step, shift layers [6,13,20,26] (zero-based), and KD temperature=2 are unchanged. The first two recovery arms use the same ordered training samples. Only the original Fisher recovery term is added; this is **not** SAP-Fisher pruning.

## Run on a new RunPod

Use a CUDA PyTorch environment with a BF16-capable GPU. The original recovery code holds a frozen dense teacher plus a student on GPU; a GPU with at least 24 GB VRAM is recommended (not a measured minimum). Python 3.10/3.11 recommended for the original pinned dependencies.

```bash
cd /workspace
git clone https://github.com/ZijianZhang22/Shift_pruning_project.git
cd Shift_pruning_project
python -m pip install -r ood_fisher/requirements.txt
bash ood_fisher/run.sh /workspace/ood_fisher_run 2>&1 | tee /workspace/ood_fisher_run.log
```

If the repository already exists, use `git pull` instead of cloning.
The script uses the **repo's original fresh_inputs.json.gz**, verifies the locked MMLU prompt and train/validation hashes in prepare_repo_matched.py, builds the matched Group Taylor mask, then runs only base/fisher via the existing run_recovery.py implementation (no MSE/PCA runs). Training checkpoints and completed summaries are reused on restart. For shell pipeline exit status in an interactive shell, run `set -o pipefail` first.

To run evaluation only after training, or retry with a smaller evaluation batch (choose a fresh OOD output folder when changing options):

```bash
python ood_fisher/evaluate.py \
  --inputs /workspace/ood_fisher_run/repo_matched_inputs.json.gz \
  --training /workspace/ood_fisher_run/mmlu \
  --out /workspace/ood_fisher_run/ood \
  --batch-size 4 --logit-chunk 32
```

For a cheap evaluation-only smoke test (not the final reported benchmark), use a different output directory and add:
`--hellaswag-limit 20 --piqa-limit 20 --wiki-max-tokens 4096 --shift-limit 16 --batch-size 1`.
Use the default full experiment for conclusions. If CUDA OOM occurs during evaluation, decrease batch size and logit chunk, use a different --out, and reuse the original training outputs.

## Test-only OOD datasets / metrics

- **MMLU**: original fixed 600 prompts and original scoring from run_recovery.py, unchanged.
- **HellaSwag**: seeded sample of 1,000 from labeled validation split. Standard HellaSwag context formatting; zero-shot continuation log-likelihood, raw accuracy and character-length-normalized accuracy.
- **PIQA**: entire labeled validation split, zero-shot continuation log-likelihood; raw and character-length-normalized accuracy.
- **WikiText-2 raw**: entire test split, same Qwen tokenizer, concatenate entries with double newlines, 1,024-token context and 512-token stride; each target token counted exactly once (all except first corpus token). Report token PPL = exp(total NLL / number of predicted tokens), not word perplexity. Lower is better.
- Both MC evaluators implement the protocol locally (not the official lm-eval package); results are intended for controlled comparisons, not guaranteed bitwise equivalent to the harness leaderboard. See the task definitions at https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks.
- OOD shift: matched, context-only prompts, 256 fixed probes per benchmark (or fewer for a small smoke test). WikiText contexts are 128-token spans sampled across the corpus. Extract the final context token at all 28 residual-stream blocks. Compute the original mean-layer NMSE, 1-CKA, biased RBF MMD², principal-angle distance, and full-vocabulary output KL against dense. No Fisher weighting is applied to OOD shift measurement; the original MMLU Fisher metric is retained separately.
- OOD evaluation snapshots dataset revisions on the first run, then locks the exact selected texts, labels, and WikiText tokens in eval_manifest.json.gz. No OOD forward pass occurs before recovery finishes. No OOD labels, texts, results or metrics participate in training, mask selection, tuning or checkpoint selection.
- WikiText PPL and MC choice scores use the same next-token likelihood procedure for all four model arms. Shift probes are not used for selecting examples; shifts are descriptive and within-task comparisons are most meaningful.

## Outputs

```text
/workspace/ood_fisher_run/
  repo_matched_inputs.json.gz
  mmlu/                         # original summaries, questions, layer metrics, adapters
  ood/
    eval_manifest.json.gz        # exact evaluation sample and dataset revisions
    eval_config.json             # model, input and adapter hashes, numerical settings
    comparison.csv               # all 4 models, all metrics
    paired_accuracy.csv          # paired bootstrap CI + exact McNemar test
    fisher_vs_standard.csv       # Fisher minus ordinary FT for every metric
    performance_deltas.csv       # dense/pruned/FT pairwise changes
    performance.png
    shift_nmse.png
    dense/ pruned/ standard_ft/ fisher_ft/
      summary.json
      hellaswag_questions.csv
      piqa_questions.csv
      wikitext_windows.csv
      *_layer_shift.csv
      *_probe_kl.csv
```

Copy the results/logs after the run:

```bash
cd /workspace
tar -czf ood_fisher_results.tar.gz ood_fisher_run ood_fisher_run.log
```

The main scientific comparison is Fisher FT vs ordinary FT with the same mask, while dense/pruned provide reference points. The working hypothesis is that reducing MMLU-induced shift may preserve other capabilities. This single-seed pilot cannot establish generality or statistically significant benefits across seeds, and held-out tasks do not imply that the original Qwen pretraining corpus never contained related data.
