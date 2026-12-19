# Multi-model pruning x recovery factorial (original MMLU + OOD)

Extends the controlled Fresh400 and previous GroupTaylor OOD experiment.
No SSR, DFSR, LM Fisher or other new repair method. The five reproducible
controlled masks are crossed with all four original recovery objectives.
Per model: 20 recovered arms, 5 pruned arms, 1 dense arm = 26 test states.
Across all four: 80 LoRA fits (32,000 optimizer steps, minus verified
reused adapters), 104 evaluated states. This is a substantial experiment.

| alias | base checkpoint | default FFN channels |
|---|---|---|
| qwen15 | Qwen/Qwen2.5-1.5B, original revision | 8960 -> 7168 |
| qwen8 | Qwen/Qwen3-8B-Base, 36 layers | 12288 -> 9856 |
| llama8 | meta-llama/Llama-3.1-8B, 32 layers | 14336 -> 11520 |
| llama3 | meta-llama/Llama-3.2-3B, 28 layers | 8192 -> 6528 |

All checkpoints are pretrained base, not instruction-tuned variants.
The two 8B models match nominal scale across families; Llama 3.2 3B adds a lower-cost family/scale comparison. Snapshot the Hugging Face commit
revision on first run and lock thereafter. Default 20% FFN channel pruning
rounded to nearest 128 (actual ~20%, 19.79%, 19.64%, 20.31%); not 20% overall
parameter pruning. Relative-depth shift layers: [6,13,20,26], [8,17,26,34],
[7,15,23,30], [6,13,20,26], zero-based.

## RunPod: existing small model

On the original environment, keep its dependencies:

    cd /workspace/Shift_pruning_project
    git pull
    nohup bash ood_factorial/run.sh --model qwen15 --out /workspace/ood_factorial_qwen15 > /workspace/ood_factorial_qwen15.log 2>&1 &
    echo $!
    tail -f /workspace/ood_factorial_qwen15.log

Original archived Fresh400 Gate/SAP mask reused on qwen15 only. If
/workspace/ood_fisher_run/repo_matched_inputs.json.gz is present, reuse
exact original GroupTaylor mask (hash checked). Otherwise recompute official
score and report exact prior hash match. If the old original training config
and adapters still exist, automatically reuse matching base/Fisher.
To reuse other previous Fresh400 adapters, explicitly provide their exact
input bundle and training directory:

    bash ood_factorial/run.sh --model qwen15 --out /workspace/ood_factorial_qwen15 --reuse /workspace/fresh_inputs.json.gz /workspace/EXACT_OLD_TRAINING_DIR

Replace the placeholder with the actual directory. --reuse can repeat.
Checks exact config, input hash, original semantic train/test, mask and
model revision, objective and rank. Rejects sweep, layer-specific and
LM-source configs. If no matching adapter remains, train that arm.
Old evaluation CSVs alone cannot substitute for model weights.

## Larger models: separate environment

Qwen3 requires a newer Transformers than original 4.46.3. Do not upgrade
the existing small-model environment in place. On a BF16 CUDA PyTorch Pod:

    cd /workspace/Shift_pruning_project
    git pull
    python -m venv --system-site-packages /workspace/venvs/factorial-large
    source /workspace/venvs/factorial-large/bin/activate
    python -m pip install -r ood_factorial/requirements-large.txt
    python -c 'import torch,transformers; print(torch.__version__,torch.cuda.is_available(),transformers.__version__)'

48 GB or larger BF16 GPU (e.g. A40/A6000) is a reasonable starting point,
not a measured minimum. Dense teacher training targets cached on CPU/disk
and teacher released before student optimization; no simultaneous 8B
dense/student weights on GPU. Official GroupTaylor parameter gradients
accumulate over chunks of 8 layers on large models to limit memory;
each chunk still sees all 32 calibration examples. Single GPU BF16,
no quantization. Large checkpoints, many adapters and reference caches
require substantial disk. If OOM, reduce --group-chunk or --batch-size,
or enable non-reentrant checkpointing, in a fresh output directory.

Full Qwen 8B:

    source /workspace/venvs/factorial-large/bin/activate
    cd /workspace/Shift_pruning_project
    nohup bash ood_factorial/run.sh --model qwen8 --out /workspace/ood_factorial_qwen8 --gradient-checkpointing > /workspace/ood_factorial_qwen8.log 2>&1 &
    echo $!

Llama 3.1 8B: first obtain access using your account at
https://huggingface.co/meta-llama/Llama-3.1-8B and authenticate locally on
the Pod (huggingface-cli login, supply your personal read token to its
interactive prompt). Do not put tokens in GitHub or logs. Run after Qwen8
if using the same GPU, or on another Pod.

    source /workspace/venvs/factorial-large/bin/activate
    cd /workspace/Shift_pruning_project
    huggingface-cli login
    nohup bash ood_factorial/run.sh --model llama8 --out /workspace/ood_factorial_llama8 --gradient-checkpointing > /workspace/ood_factorial_llama8.log 2>&1 &
    echo $!

Llama 3.2 3B: obtain access at https://huggingface.co/meta-llama/Llama-3.2-3B and authenticate locally with the same Hugging Face account. Use the large-model environment (do not need to create it again), and run:

    source /workspace/venvs/factorial-large/bin/activate
    cd /workspace/Shift_pruning_project
    git pull
    nohup bash ood_factorial/run.sh --model llama3 --out /workspace/ood_factorial_llama3 --gradient-checkpointing > /workspace/ood_factorial_llama3.log 2>&1 &
    echo $!

All 20 recovery arms, 5 pruning-only models and dense use the same locked data and evaluation as the other checkpoints. This is a separate output directory; no weights or masks are shared between Llama 3B and 8B.

Optional pre-specified smaller pilot on new model:

    bash ood_factorial/run.sh --model qwen8 --out /workspace/ood_factorial_qwen8 --gradient-checkpointing --pruners repo_group_matched sap_fisher --recoveries base fisher

Same output directory can later expand to all pruners/recoveries with
identical model, steps and numerical config; all five masks prepared up
front. --phase prepare, train, eval, all supported. Checkpoints every 50
steps, completed arms and teacher/dense caches reused. Evaluation reports
missing requested arms as incomplete. A shorter --steps test must use
another output path and is not a 400-step comparison.

## Pruning and recovery definitions

- GroupTaylor official torch-pruning 1.6.1 GroupTaylorImportance, sum,
  multivariable=False; local coupled gate/up outputs and down input.
- Gate Taylor activation × gradient absolute summed score.
- SAP-MSE rank(Taylor) + rank(activation energy weighted by down-proj energy).
- SAP-PCA rank(Taylor) + rank(activation energy weighted by leading 32
  down-proj weight-space output directions). Fresh400 proxy, not historical
  activation PCA pruning.
- SAP-Fisher rank(Taylor) + rank(squared activation-gradient contribution).
All same initial 32 locked MMLU aux_train rows, same CE, per-layer channel
count and calibration seed. Larger model masks regenerated from equations,
never transplant indices. Archived early_group/recent_group/joint/sequential
methods are not reproducible cross-family from the Fresh400 generator
and are excluded from the new factorial.

Recovery: 400 steps x 2 examples, same 1024 MMLU aux_train sample pool and
seeded order. Frozen backbone, LoRA r16/alpha32, q/v/gate/up/down projections,
AdamW 2e-4 cosine warmup; CE + 0.25 choice-level KD T2. MSE/PCA/Fisher
add normalized shift loss weight 0.1 on four relative-depth block outputs.
PCA rank96 teacher basis and diagonal Fisher same first128 recovery rows.
128 MMLU val examples, final 400 step adapter. No OOD inputs used for
mask building, fitting, checkpoint/scale selection. Numerical differences
possible across library versions; original model mask exact when reused.

## Exact data/sample protocol

- MMLU: exact original 600 Fresh400 test IDs, six subjects; train/validation
  semantic manifests and original answer permutations. Retokenize other
  models. Original Qwen scoring preserved; new models verify uniform
  one-token A/B/C/D continuation at Answer: boundary (fail explicitly if
  incompatible). No chat template or added BOS. No per-model row filtering.
- HellaSwag: exact 1000 previous validation questions; PIQA: exact 1838.
  Dataset revisions pinned and semantic hash verified against previously
  uploaded OOD manifest. Raw + character-length-normalized accuracy, same
  zero-shot continuation likelihood protocol.
- WikiText-2 raw test: identical pinned corpus, double-newline joining,
  context 1024, stride 512, each next target counted once. Check original
  Qwen tokenizer hash. Model-native tokenizer. Absolute token PPL not
  comparable across tokenizers; compare relative PPL changes within model.
  Bits per corpus UTF-8 byte also reported (first token not scored;
  model-token context lengths differ).
- 256 context-only OOD probes each; HellaSwag/PIQA same IDs and text.
  WikiText original Qwen 128-token contexts decoded for other tokenizers
  (possible minor boundary-character differences). All-layer NMSE, 1-CKA,
  biased MMD2, principal-angle distance, output KL against each own dense
  model. Leading subspace distance uses sample-Gram eigendecomposition,
  algebraically equivalent to the original SVD with numerical tolerance;
  runtime synthetic equivalence test and low-rank fallback. MMLU also
  choice-Fisher shift. Shift magnitudes not directly
  comparable across representation geometries.

## Outputs

Each output directory: locked masks/config/data, teacher and dense cache,
adapter files, training history, eval summaries + questions/windows/layer
metrics per arm, comparison.csv, paired_accuracy.csv (McNemar and paired
bootstrap), paired_ppl.csv (16-window contiguous block bootstrap).
Pairs vs dense, same-mask pruned, same-mask Standard FT, and GroupTaylor
same recovery. Fixed-checkpoint confidence intervals, not across seeds;
no multiple comparison correction. Compare only complete requested arms.

Merge outputs and generate absolute/gain heatmaps (after copying to one
machine):

    python ood_factorial/combine.py /workspace/ood_factorial_qwen15 /workspace/ood_factorial_qwen8 /workspace/ood_factorial_llama8 /workspace/ood_factorial_llama3 --out /workspace/ood_factorial_combined

Package each completed model separately (keep adapters, .pt caches on Pod
if needing resume). Example:

    cd /workspace
    tar --exclude='*.pt' --exclude='*.safetensors' --exclude='*.bin' -czf ood_factorial_qwen8_analysis.tar.gz ood_factorial_qwen8 ood_factorial_qwen8.log

Change names to qwen15/llama8/llama3 for other runs. Options before arguments.
Local checks: syntax, synthetic plots. Actual CUDA integration, new model
downloads and VRAM unverified.
