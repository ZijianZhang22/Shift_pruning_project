# Reproducibility guide

This document describes the reported E6/E7 focused comparison and links the isolated ablations to their original run instructions. It does not start any GPU job.

## 1. Reported configuration

| Setting | Qwen2.5-1.5B | Qwen3-8B-Base |
| --- | --- | --- |
| HF model | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen3-8B-Base` |
| HF revision | `8faed761d45a263340a0528343f099c05c9a4323` | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| Transformer blocks | 28 | 36 |
| Intermediate FFN channels | 8,960 → 7,168 | 12,288 → 9,856 |
| Fraction of FFN channels pruned | 20.00% | 19.79% |
| Constrained block indices (zero-based) | 6, 13, 20, 26 | 8, 17, 26, 34 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers / PEFT | 4.46.3 / 0.13.2 | 4.52.4 / 0.15.2 |
| Gradient checkpointing | off | on |
| Evaluation batch size | 4 | 2 |

The original configs are included in [results/configs](../results/configs/). Model revision hashes are Hugging Face snapshot revisions, not repository Git commits.

Common recovery settings:

- Calibration: first 32 locked MMLU auxiliary-training examples. Recovery pool: 1,024 examples. Validation: 128. Held-out test: 600.
- Seed 42, 400 optimizer steps, two ordered examples per optimizer step (800 sample uses, from the 1,024-example pool).
- Frozen backbone, LoRA rank 16, alpha 32, dropout 0. Target modules: q_proj, v_proj, gate_proj, up_proj, down_proj.
- AdamW learning rate 2e-4, cosine decay with 20 warmup steps, gradient norm clipping 1.0.
- Four-choice CE + 0.25 choice-level KD (temperature 2); Fisher recovery adds 0.1 normalized Fisher-weighted hidden-state error.
- Frozen dense-teacher training targets and weights; first 128 recovery samples estimate normalized activation Fisher. Final 400-step adapter, not selected on OOD performance.

The 1.5B focused runner loads its archived SAP-Fisher mask, collects dense reference probes and evaluates only new SAP-Fisher states; the dense/Group Taylor full-benchmark rows are reused from E1. It is not an independent re-evaluation of all seven states. The 8B runner calibrates its two masks and evaluates all seven states.

## 2. Data locks and metrics

The committed [fresh_inputs.json.gz](../fresh_inputs.json.gz) contains the original locked MMLU data and masks. [fresh_data_lock.json](../fresh_data_lock.json) records archive and semantic hashes, sample counts and original model/data revisions. Before reproducing the locked experiment:

```bash
printf '%s  %s\n' '2360e81342c6e896dc5f6f44484bfa6e25bc386f922c2efc5ac953a609eb07d1' fresh_inputs.json.gz | sha256sum --check
```

Do not regenerate or replace this file when reproducing the archived results. `prepare_fresh.py` is the original mask-generation program; `restore_fresh_data.py` restores original semantic MMLU rows for the matched baseline. The focused runner retokenizes the same semantic examples per model and checks the answer boundary for the one-token choice scores. Manifests preserve pinned dataset revisions and sample checks.

| Task | Split/protocol | Count |
| --- | --- | ---: |
| MMLU | Locked test IDs from six subjects; A/B/C/D choice CE/accuracy | 600 |
| HellaSwag | Locked labeled validation subset; continuation log-likelihood | 1,000 |
| PIQA | Full labeled validation set; continuation log-likelihood | 1,838 |
| WikiText-2 raw | Locked test corpus, double-newline joining, native tokenizer, 1,024 context, 512 stride; score each target once | 299,077 predicted tokens in the reported runs |

MC summary tables use character-length-normalized accuracy for HellaSwag and PIQA. WikiText PPL is exp(total NLL / predicted token count). It is not a percentage. Native-token PPL should be compared within a model, not across different tokenizers. The full runner also records bits per corpus UTF-8 byte.

### Shift measurements

MMLU shift is evaluated on the 600 test prompts. OOD shift uses 256 matched final-context-token probes per task. All-layer mean NMSE, 1−CKA, biased MMD², principal-angle distance, and output KL compare the pruned/recovered checkpoint to its own dense teacher. The directly constrained layers are not the same as the set of layers used to report mean NMSE.

### E7 subspace analysis

- Centered hidden-state PCA: 256 held-out probes per task; ranks 8, 16 and 32. Compare basis overlap within the same layer and model.
- Gradient direction analysis: 128 calibration examples per task; row-normalized, uncentered SVD at rank 16. Diagonal Fisher uses squared raw gradients.
- Overlap is the mean squared canonical correlation (normalized squared Frobenius norm of basis inner products for equal rank). The PCA isotropic reference is rank / hidden dimension. Split-half agreement is a descriptive reliability check, not a formal null distribution.
- MMLU / HellaSwag / PIQA use choice-gradient objectives; WikiText uses next-token CE. E7 is post hoc analysis and does not feed back into the E6 training loss.
- Compare relative patterns within each model rather than assuming a common cross-model coordinate system.

E2b is explicitly different: LM Fisher uses 128 WikiText-2 **training** contexts to estimate weights, while adapter recovery still uses MMLU. This is not the same setting as E6.

## 3. Environment

Use an existing BF16 CUDA PyTorch image and separate dependency environments. Start with the original pinned dependencies, `ood_fisher/requirements.txt`, for Qwen 1.5B. For Qwen3 and supported larger models use `ood_factorial/requirements-large.txt`. Do not upgrade the original environment in place.

A GPU with 48GB or more VRAM is a reasonable 8B starting point; this is not a measured minimum. Full dense model checkpoints, training states and reference caches need substantial persistent storage. Do not put authentication tokens or model weights in Git. Llama models may need access to the upstream checkpoint; they are outside the confirmed E6 results.

## 4. Reproduce E6/E7

The experimental Git revision is `7795af7e0da4cfb3dce915b9e31c3221586d8c28`. Clone or use an existing checkout of that revision. Run from the repository root.

### Original 1.5B matched baseline (E1, if needed)

```bash
python -m pip install -r ood_fisher/requirements.txt
bash ood_fisher/run.sh /workspace/ood_fisher_run
```

E2–E5 depend on the original baseline run to varying degrees. See each [experiment directory](EXPERIMENTS.md) for exact prerequisites. This baseline run is **not required to duplicate the archived rows** in the 1.5B focused comparison.

### Focused 1.5B

```bash
nohup bash -c 'python -u ood_factorial/focused.py --model qwen15 --out /workspace/focused_qwen15 && python -u ood_factorial/task_overlap.py --run-dir /workspace/focused_qwen15' > /workspace/qwen15_full.log 2>&1 &
tail -f /workspace/qwen15_full.log
```

### Focused 8B (separate environment)

```bash
python -m pip install -r ood_factorial/requirements-large.txt
nohup bash -c 'python -u ood_factorial/focused.py --model qwen8 --out /workspace/focused_qwen8 --gradient-checkpointing && python -u ood_factorial/task_overlap.py --run-dir /workspace/focused_qwen8' > /workspace/qwen8_full.log 2>&1 &
tail -f /workspace/qwen8_full.log
```

**Revision note:** the focused runner fixes its pruning/steps/seed design and disallows a custom `--revision` argument; for a fresh large-model output it resolves the current HF snapshot and then locks it in `config.json`. Compare that revision with the reported one above before interpreting a reproduction. To resume the exact reported configuration, retain its config and compatible software environment. Do not claim exact reproduction after a model revision or numerical setting changes.

### Broader factorial runner (optional)

```bash
python -u ood_factorial/run.py --model qwen8 --out /workspace/factorial_qwen8 --gradient-checkpointing
```

This executes the broader design (5 pruners × 4 recovery objectives per model by default), not the focused E6 comparison. See [ood_factorial README](../ood_factorial/README.md) for selective pruners and recoveries, Llama aliases, reuse, and phase options. The focused and full-factorial output directories must remain separate.

## 5. Outputs, resume and archiving

Typical focused run directory:

```text
focused_qwen8/
  config.json
  data_provenance.json
  mmlu_rows.json.gz
  masks.json.gz
  ood_manifest.json.gz
  teacher_train.pt
  dense_refs.pt
  training/<pruner>/<recovery>/...  # checkpoints, adapters, training.csv, trained.json
  eval/<arm>/...                   # summary.json, test questions/windows, layer shifts
  comparison.csv
  paired_accuracy.csv
  paired_ppl.csv
  task_overlap/                    # PCA, gradient, split-half and protocol outputs
```

For 1.5B, report `comparison_with_historical.csv` and preserve its `historical_baseline_provenance.json`. Other artifacts can have different filenames in the original E1–E5 runners. The runner locks configuration and validates masks/manifests; reusing the same command and original run directory is the supported resume pattern. New settings require a new output directory. Keep cached `.pt` data if you want to rerun overlap or resume. Use `--pca-only` on the task-overlap script for CPU-only PCA from its existing dense reference cache.

To archive analysis outputs without large weights (for each model independently):

```bash
cd /workspace
tar --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin' --exclude='*.npz' \
    -czf qwen8_focused_analysis.tar.gz focused_qwen8 qwen8_full.log
```

For 1.5B replace the run directory, log and archive names accordingly. This compact archive cannot restore trained adapters or large caches; retain them separately before deleting a Pod. Original compact archives are separate from the lightweight proposed GitHub results folder.

## 6. Statistical interpretation

Reported paired accuracy results use paired test-item bootstrap intervals and exact McNemar tests. Perplexity comparisons use contiguous 16-window block bootstrap. These intervals estimate variation over fixed evaluation items/windows, not across independently trained checkpoints. No multiple-comparison correction is applied. Avoid inferring paired significance from aggregate rows, using test-selected hyperparameters for confirmatory claims, or describing a two-model observation as universal.
