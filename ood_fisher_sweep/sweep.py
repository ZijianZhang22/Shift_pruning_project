"""Extend a completed ood_fisher run to Fisher lambda=.01 and 1.0, with no new baseline training."""
import argparse
import gc
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ood_fisher"))
import evaluate as E

WEIGHTS = {"fisher_0p01": .01, "fisher_1p0": 1.0}
OLD_ARMS = dict(E.ARM_FOLDERS)
ORDER = ["dense", "pruned", "standard_ft", "fisher_0p01", "fisher_ft", "fisher_1p0"]
DISPLAY = ["Dense", "Pruned", "FT (0)", "Fisher (0.01)", "Fisher (0.1)", "Fisher (1.0)"]
WEIGHT_MAP = {"dense": None, "pruned": None, "standard_ft": 0.0, "fisher_ft": .1, **WEIGHTS}
MASK_NAME = "repo_group_matched"


def read_json(path):
    return json.loads(Path(path).read_text())


def train_folder(a, arm):
    if arm in OLD_ARMS:
        return a.original / "mmlu" / OLD_ARMS[arm]
    return a.out / "training" / arm / MASK_NAME / "fisher"


def eval_folder(a, arm):
    return (a.original / "ood" if arm in OLD_ARMS else a.out / "ood") / arm


def load_original(a):
    """Check the training/manifest provenance instead of creating a fresh mask or data sample."""
    original = a.original
    inputs = original / "repo_matched_inputs.json.gz"
    old_cfg = read_json(original / "mmlu/config.json")
    old_eval = read_json(original / "ood/eval_config.json")
    manifest_path = original / "ood/eval_manifest.json.gz"
    required = dict(model_revision=E.REV, steps=400, test_limit=600, seed=42, lr=2e-4,
                    rank=16, alpha=32, kd_weight=.25, temperature=2., shift_weight=.1,
                    inputs_sha256=E.sha_file(inputs))
    assert all(old_cfg.get(k) == v for k, v in required.items()), "Original training config mismatch"
    assert old_eval["inputs_sha256"] == required["inputs_sha256"]
    assert old_eval["manifest_sha256"] == E.sha_file(manifest_path), "OOD manifest mismatch"
    with gzip.open(inputs, "rt") as f:
        archive = json.load(f)
    with gzip.open(manifest_path, "rt") as f:
        manifest = json.load(f)
    assert manifest["spec"]["model"] == E.MODEL and manifest["spec"]["model_revision"] == E.REV
    mask = archive["masks"][MASK_NAME]
    assert hashlib.sha256(json.dumps(mask).encode()).hexdigest() == old_eval["mask_sha256"]
    assert len(mask) == 28 and all(len(k) == len(set(k)) == 7168 and min(k) >= 0 and max(k) < 8960 for k in mask)
    assert len(archive["test"]) == 600 and len(archive["mc"]["train"]) == 1024 and len(archive["mc"]["validation"]) == 128
    sources = {}
    for arm in OLD_ARMS:
        tr = train_folder(a, arm)
        ev = eval_folder(a, arm)
        assert E.sha_file(tr / "summary.json") == old_eval["sources"][arm]["summary_sha256"]
        sources[arm] = {k: E.sha_file(f) for k, f in {
            "mmlu_summary": tr / "summary.json", "mmlu_questions": tr / "questions.csv",
            "ood_summary": ev / "summary.json", "hellaswag_questions": ev / "hellaswag_questions.csv",
            "piqa_questions": ev / "piqa_questions.csv", "wikitext_windows": ev / "wikitext_windows.csv"
        }.items()}
    # Reuse the exact default comparison settings, including numerical batch settings.
    for name in ("context", "stride", "batch_size", "logit_chunk"):
        setattr(a, name, old_eval[name])
    a.out.mkdir(parents=True, exist_ok=True)
    E.lock_json(a.out / "sweep_config.json", {
        "original_training_config_sha256": E.sha_file(original / "mmlu/config.json"),
        "original_eval_config_sha256": E.sha_file(original / "ood/eval_config.json"),
        "manifest_sha256": E.sha_file(manifest_path),
        "inputs_sha256": E.sha_file(inputs), "mask_sha256": old_eval["mask_sha256"],
        "old_results": sources, "weights": WEIGHT_MAP,
        "context": a.context, "stride": a.stride, "batch_size": a.batch_size,
        "logit_chunk": a.logit_chunk, "torch_version": torch.__version__,
    })
    return inputs, mask, manifest, old_cfg


def copy_baselines(a, train_out):
    # Only copy existing small metric files. No adapter or optimizer copy, no retraining.
    for arm in ("dense", "pruned", "standard_ft"):
        src = train_folder(a, arm)
        dst = train_out / OLD_ARMS[arm]
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "questions.csv", "layer_shift.csv", "domain_accuracy.csv"):
            if not (src / name).exists():
                continue
            target = dst / name
            if target.exists():
                assert E.sha_file(target) == E.sha_file(src / name), f"Copied baseline changed: {target}"
            else:
                shutil.copyfile(src / name, target)


def verify_new_training(a, arm, old_cfg):
    tr = train_folder(a, arm)
    cfg = read_json(a.out / "training" / arm / "config.json")
    expected = dict(old_cfg, shift_weight=WEIGHTS[arm])
    assert cfg == expected, f"New arm config differs beyond lambda: {arm}"
    assert int(pd.read_csv(tr / "training.csv").step.iloc[-1]) == 400
    assert len(pd.read_csv(tr / "questions.csv")) == 600
    adapter = {f.name: E.sha_file(f) for f in sorted((tr / "adapter").iterdir()) if f.is_file()}
    assert any(k in adapter for k in ("adapter_model.safetensors", "adapter_model.bin"))
    return {"summary_sha256": E.sha_file(tr / "summary.json"),
            "questions_sha256": E.sha_file(tr / "questions.csv"), "adapter": adapter}


def train(a, inputs, old_cfg):
    for arm, weight in WEIGHTS.items():
        target = a.out / "training" / arm
        copy_baselines(a, target)
        if (train_folder(a, arm) / "summary.json").exists():
            verify_new_training(a, arm, old_cfg)
            print("Reusing completed recovery:", arm, flush=True)
            continue
        cmd = [sys.executable, str(HERE / "train_weight.py"), "--inputs", str(inputs),
               "--out", str(target), "--masks", MASK_NAME, "--stage", "custom",
               "--steps", "400", "--test-limit", "600", "--shift-weight", str(weight)]
        print("Training", arm, "lambda", weight, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        verify_new_training(a, arm, old_cfg)


def model_row(arm, r):
    row = dict(arm=arm, shift_weight=WEIGHT_MAP[arm], mmlu_accuracy_pct=r["mmlu"]["accuracy_pct"])
    row.update({f"mmlu_{k}": r["mmlu"][k] for k in E.LAYER_METRICS + ["output_kl", "choice_fisher_shift"]})
    for task in ("hellaswag", "piqa"):
        for k in ("accuracy_pct", "accuracy_norm_pct"):
            row[f"{task}_{k}"] = r[task][k]
    for k in ("perplexity", "nll_per_token"):
        row[f"wikitext_{k}"] = r["wikitext"][k]
    for task in E.TASKS:
        for k in E.LAYER_METRICS + ["output_kl"]:
            row[f"{task}_{k}"] = r["shift"][task][k]
    return row


def paired_wiki(a, baseline, target):
    x = pd.read_csv(eval_folder(a, baseline) / "wikitext_windows.csv")
    y = pd.read_csv(eval_folder(a, target) / "wikitext_windows.csv")
    assert x.end_token.equals(y.end_token) and x.n_tokens.equals(y.n_tokens)
    n = x.n_tokens.to_numpy()
    d = y.nll.to_numpy() - x.nll.to_numpy()
    mean = float(d.sum() / n.sum())
    rng = np.random.default_rng(42)
    block = 16
    # Exploratory circular block bootstrap over ordered adjacent windows; not a seed-level CI.
    reps = []
    for _ in range(3000):
        starts = rng.integers(0, len(d), math.ceil(len(d) / block))
        idx = ((starts[:,None] + np.arange(block)) % len(d)).ravel()[:len(d)]
        reps.append(d[idx].sum() / n[idx].sum())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(baseline=baseline, target=target, n_windows=len(d), n_tokens=int(n.sum()),
                delta_nll=mean, ppl_relative_change_pct=100*math.expm1(mean),
                ci_low_pct=100*math.expm1(lo), ci_high_pct=100*math.expm1(hi), block_windows=block)


def summarize(a):
    out = a.out / "ood"
    out.mkdir(exist_ok=True)
    rows = []
    for arm in ORDER:
        path = eval_folder(a, arm) / "summary.json"
        if path.exists():
            rows.append(model_row(arm, read_json(path)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison.csv", index=False)
    if len(df) != len(ORDER):
        return
    # Every new comparison uses identical examples and the original stratified MMLU bootstrap.
    accuracy, ppl = [], []
    pairs = [(base, target) for i, base in enumerate(ORDER) for target in ORDER[i+1:]]
    for base, target in pairs:
        for task in ("mmlu", "hellaswag", "piqa"):
            if task == "mmlu":
                x = pd.read_csv(train_folder(a, base) / "questions.csv")
                y = pd.read_csv(train_folder(a, target) / "questions.csv")
                cols = ["correct"]
            else:
                x = pd.read_csv(eval_folder(a, base) / f"{task}_questions.csv")
                y = pd.read_csv(eval_folder(a, target) / f"{task}_questions.csv")
                cols = ["correct", "correct_norm"]
            for col in cols:
                accuracy.append(dict(baseline=base, target=target, task=task, metric=col,
                                     **E.paired_stats(x, y, col)))
        ppl.append(paired_wiki(a, base, target))
    pd.DataFrame(accuracy).to_csv(out / "paired_accuracy.csv", index=False)
    pd.DataFrame(ppl).to_csv(out / "paired_ppl.csv", index=False)
    results = df.drop(columns="shift_weight").set_index("arm")
    for base in ("standard_ft", "fisher_ft", "pruned"):
        diffs = results.subtract(results.loc[base])
        diffs.to_csv(out / f"delta_vs_{base}.csv")
    # Plot lambda sweep only among recovery arms; dense/pruned are reference lines.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ft = df[df.shift_weight.notna()].sort_values("shift_weight")
    xs = np.arange(len(ft))
    labels = ["0 (FT)", "0.01", "0.1", "1.0"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [("mmlu_accuracy_pct", "MMLU accuracy (%) ↑"),
              ("hellaswag_accuracy_norm_pct", "HellaSwag normalized accuracy (%) ↑"),
              ("piqa_accuracy_norm_pct", "PIQA normalized accuracy (%) ↑"),
              ("wikitext_perplexity", "WikiText token PPL ↓")]
    for ax, (key, label) in zip(axes.ravel(), panels):
        ax.plot(xs, ft[key], "o-", color="#247c73", linewidth=2, label="Recovery")
        for idx, v in enumerate(ft[key]):
            ax.annotate(f"{v:.3f}", (idx, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        # Dense/pruned references in legend/output table, but show recovery differences at readable scale.
        if key != "wikitext_perplexity":
            ax.axhline(results.loc["pruned", key], color="gray", linestyle="--", label="Pruned")
        else:
            ax.axhline(results.loc["pruned", key], color="gray", linestyle="--", label="Pruned")
        ax.set_xticks(xs, labels); ax.set_xlabel("Fisher loss weight (categorical)")
        ax.set_title(label); ax.margins(y=.18); ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lambda_performance.png", dpi=180)
    plt.close(fig)
    # Relative changes make the heterogeneous metrics interpretable without mixing units.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, task in zip(axes.ravel(), ["mmlu"] + E.TASKS):
        for k, label in [("nmse","NMSE"), ("one_minus_cka","1-CKA"), ("mmd2_biased","MMD²"),
                         ("principal_angle_distance","Subspace"), ("output_kl","Output KL")]:
            col=f"{task}_{k}"
            ax.plot(xs, 100*(ft[col].to_numpy()/results.loc["standard_ft",col]-1), "o-", label=label)
        ax.axhline(0, color="gray", linestyle="--")
        ax.set_title(task.upper()); ax.set_xticks(xs, labels)
        ax.set_xlabel("Fisher loss weight (categorical)"); ax.set_ylabel("Change vs ordinary FT (%)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lambda_shift.png", dpi=180)
    plt.close(fig)
    print("Complete:", out / "comparison.csv", flush=True)


def evaluate(a, mask, manifest, old_cfg):
    out = a.out / "ood"
    out.mkdir(exist_ok=True)
    # Persist source provenance before evaluating; prevent mixing adapters on resume.
    sources = {arm: verify_new_training(a, arm, old_cfg) for arm in WEIGHTS}
    E.lock_json(out / "new_adapters.json", sources)
    pending = [arm for arm in WEIGHTS if not (eval_folder(a, arm) / "summary.json").exists()]
    if not pending:
        summarize(a)
        return
    torch.set_num_threads(min(8, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Cache only the dense shift reference on the locked probes. No baseline PPL/MC rerun.
    print("Collecting dense hidden-state references on existing OOD probes only.", flush=True)
    dense = E.load_model("dense", mask, a.original / "mmlu")
    refs = {task: E.collect_probes(dense, tok, manifest["probes"][task], a) for task in E.TASKS}
    del dense
    gc.collect()
    torch.cuda.empty_cache()
    for arm in pending:
        print("\n=== Evaluating", arm, "===", flush=True)
        folder = eval_folder(a, arm)
        folder.mkdir(exist_ok=True)
        model = E.load_model("fisher_ft", mask, a.out / "training" / arm)
        result = dict(mmlu=read_json(train_folder(a, arm) / "summary.json"), shift={})
        for task in ("hellaswag", "piqa"):
            result[task] = E.evaluate_mc(model, tok, manifest["choices"][task], a, folder, task)
        result["wikitext"] = E.evaluate_wiki(model, tok, manifest["wiki_ids"], a, folder)
        for task in E.TASKS:
            result["shift"][task], _ = E.shift_summary(model, tok, manifest["probes"][task],
                                                       a, folder, task, refs[task])
        E.write_json(folder / "summary.json", result)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        summarize(a)
    summarize(a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out", type=Path, default=Path("/workspace/ood_fisher_sweep_run"))
    p.add_argument("--stage", choices=["all", "train", "eval", "check"], default="all")
    a = p.parse_args()
    a.original = a.original.resolve()
    a.out = a.out.resolve()
    assert a.original != a.out and a.original not in a.out.parents, "Choose a separate sweep output directory"
    inputs, mask, manifest, cfg = load_original(a)
    print("Verified original mask, MMLU inputs, held-out manifest and all four prior results.", flush=True)
    if a.stage == "check":
        print("PLAN: two new Fisher recovery runs, weights .01 and 1.0, 400 steps each.", flush=True)
        return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA GPU required"
    if a.stage in ("all", "train"):
        train(a, inputs, cfg)
    if a.stage in ("all", "eval"):
        evaluate(a, mask, manifest, cfg)


if __name__ == "__main__":
    main()
