"""Evaluation-only extension of the locked Group Taylor/Fisher Fresh400 run.

No OOD examples are used for pruning, recovery, checkpoint selection or tuning.
MC protocol: zero-shot continuation log-likelihood (raw and character-normalized).
WikiText: token perplexity with overlapping windows and exact target counting.
Shift: same original layer metrics on a fixed subset of context-only prompts.
"""
import argparse
import gc
import gzip
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_recovery import MODEL, REV, prune, score_metrics, seed

ARM_FOLDERS = {
    "dense": "dense",
    "pruned": "repo_group_matched/pruned",
    "standard_ft": "repo_group_matched/base",
    "fisher_ft": "repo_group_matched/fisher",
}
LAYER_METRICS = ["nmse", "one_minus_cka", "mmd2_biased", "principal_angle_distance"]
TASKS = ["hellaswag", "piqa", "wikitext"]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def lock_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Configuration changed; use a new output directory: {path}")
    else:
        write_json(path, value)


def wiki_windows(ids, context, stride):
    """Yield (tokens, first target index, global end); count each target once."""
    if not 0 < stride < context or len(ids) < 2:
        raise ValueError("Require 0 < stride < context and at least two tokens")
    end = min(context, len(ids))
    previous_end = 1
    while True:
        begin = max(0, end - context)
        start = max(previous_end, begin + 1) - begin
        assert 1 <= start < end - begin
        yield ids[begin:end], start, end
        previous_end = end
        if end == len(ids):
            break
        end = min(len(ids), end + stride)


def clean_hellaswag(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r" +", " ", re.sub(r"\[.*?\]", "", text)).strip()


def fixed_indices(n, limit, random_seed):
    if limit <= 0 or limit >= n:
        return list(range(n))
    return sorted(np.random.default_rng(random_seed).choice(n, limit, replace=False).tolist())


def make_manifest(a, tokenizer):
    path = a.out / "eval_manifest.json.gz"
    spec = {
        "model": MODEL, "model_revision": REV, "seed": 42,
        "hellaswag_limit": a.hellaswag_limit, "piqa_limit": a.piqa_limit,
        "wiki_max_tokens": a.wiki_max_tokens, "shift_limit": a.shift_limit,
        "wiki_shift_context": a.wiki_shift_context,
        "protocol": "ood_fisher_v1",
    }
    if path.exists():
        with gzip.open(path, "rt") as f:
            manifest = json.load(f)
        if manifest["spec"] != spec:
            raise RuntimeError("Evaluation manifest changed; choose a new --out.")
        return manifest
    api = HfApi()
    choices = {}
    revisions = {}
    for name, repo, limit, rng_seed in [
        ("hellaswag", "Rowan/hellaswag", a.hellaswag_limit, 42),
        ("piqa", "baber/piqa", a.piqa_limit, 43),
    ]:
        revision = api.dataset_info(repo).sha
        ds = load_dataset(repo, split="validation", revision=revision)
        revisions[name] = dict(repo=repo, revision=revision, split="validation")
        rows = []
        for i in fixed_indices(len(ds), limit, rng_seed):
            r = ds[i]
            if name == "hellaswag":
                ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
                prompt = clean_hellaswag(r["activity_label"] + ": " + ctx)
                options = [clean_hellaswag(x) for x in r["endings"]]
            else:
                prompt = f"Question: {r['goal']}\nAnswer:"
                options = [r["sol1"], r["sol2"]]
            gold = int(r["label"])
            assert 0 <= gold < len(options) and all(options) and prompt
            rows.append(dict(id=f"{name}:{i}", prompt=prompt, options=options, gold=gold))
        choices[name] = rows
        print(f"Locked {name}: {len(rows)}/{len(ds)} validation examples, {revision}", flush=True)
    repo = "Salesforce/wikitext"
    revision = api.dataset_info(repo).sha
    ds = load_dataset(repo, "wikitext-2-raw-v1", split="test", revision=revision)
    revisions["wikitext"] = dict(repo=repo, revision=revision, config="wikitext-2-raw-v1", split="test")
    ids = tokenizer.encode("\n\n".join(ds["text"]), add_special_tokens=False)
    full_count = len(ids)
    if a.wiki_max_tokens:
        ids = ids[:a.wiki_max_tokens]
    assert len(ids) >= 2
    probes = {}
    for j, name in enumerate(("hellaswag", "piqa")):
        probes[name] = [
            dict(id=choices[name][i]["id"], input_ids=tokenizer.encode(
                choices[name][i]["prompt"], add_special_tokens=False))
            for i in fixed_indices(len(choices[name]), a.shift_limit, 52 + j)
        ]
    count = min(a.shift_limit, len(ids) - 1)
    # Context windows sampled uniformly across the corpus; no next-token labels used.
    ends = np.linspace(2, len(ids), count, dtype=int)
    probes["wikitext"] = [
        dict(id=f"wiki_end:{end}", input_ids=ids[max(0, int(end) - a.wiki_shift_context):int(end)])
        for end in ends
    ]
    assert all(len(v) >= 2 and all(r["input_ids"] for r in v) for v in probes.values())
    manifest = dict(spec=spec, revisions=revisions, choices=choices, wiki_ids=ids,
                    wiki_full_token_count=full_count, probes=probes)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(manifest, f, separators=(",", ":"))
    tmp.replace(path)
    print(f"Locked WikiText: {len(ids)}/{full_count} tokens, {revision}", flush=True)
    return manifest


def core(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def batch_chunks(seq, size):
    for start in range(0, len(seq), size):
        yield seq[start:start + size]


def padded(ids, pad_id, device):
    lengths = torch.tensor([len(x) for x in ids], device=device, dtype=torch.long)
    width = int(lengths.max())
    x = torch.full((len(ids), width), pad_id, device=device, dtype=torch.long)
    for n, row in enumerate(ids):
        x[n, :len(row)] = torch.tensor(row, device=device)
    return x, torch.arange(width, device=device)[None, :] < lengths[:, None], lengths


@torch.inference_mode()
def continuation_nll(model, sequences, starts, pad_id, logit_chunk):
    """Sum autoregressive NLL over target tokens only, including the first continuation token."""
    net = core(model)
    device = next(net.parameters()).device
    ids, mask, lens = padded(sequences, pad_id, device)
    if any(not 1 <= start < len(seq) for start, seq in zip(starts, sequences)):
        raise ValueError("Continuation must have a nonempty context and nonempty target")
    states = net.model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                       return_dict=True).last_hidden_state
    start = torch.tensor(starts, device=device)[:, None]
    pos = torch.arange(ids.shape[1], device=device)[None, :]
    batch_ix, target_ix = ((pos >= start) & mask).nonzero(as_tuple=True)
    result = torch.zeros(len(sequences), device=device, dtype=torch.float32)
    for i in range(0, len(target_ix), logit_chunk):
        b, t = batch_ix[i:i+logit_chunk], target_ix[i:i+logit_chunk]
        logits = net.lm_head(states[b, t - 1]).float()
        nll = F.cross_entropy(logits, ids[b, t], reduction="none")
        result.index_add_(0, b, nll)
    counts = lens - start.flatten()
    return result.cpu().numpy(), counts.cpu().numpy()


def encode_option(tokenizer, prompt, option):
    prompt = prompt.rstrip()
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer.encode(prompt + " " + option.lstrip(), add_special_tokens=False)
    # Handle rare token-boundary merges by scoring from the first differing token.
    n = 0
    for x, y in zip(prefix, full):
        if x != y:
            break
        n += 1
    assert 0 < n < len(full), "Empty context or continuation tokenization"
    return full, n, n != len(prefix)


def evaluate_mc(model, tokenizer, rows, a, folder, name):
    flat, starts, boundary_merges = [], [], 0
    sizes = []
    for row in rows:
        sizes.append(len(row["options"]))
        for opt in row["options"]:
            full, n, merged = encode_option(tokenizer, row["prompt"], opt)
            flat.append(full)
            starts.append(n)
            boundary_merges += int(merged)
    # Sort by length to reduce padding, restore the exact original ordering.
    order = sorted(range(len(flat)), key=lambda i: len(flat[i]))
    nll = np.empty(len(flat))
    counts = np.empty(len(flat), dtype=int)
    for group in batch_chunks(order, a.batch_size):
        loss, tokens = continuation_nll(model, [flat[i] for i in group], [starts[i] for i in group],
                                        tokenizer.pad_token_id, a.logit_chunk)
        nll[group], counts[group] = loss, tokens
    results = []
    offset = 0
    for row, size in zip(rows, sizes):
        scores = -nll[offset:offset+size]
        normalized = scores / np.array([max(len(opt), 1) for opt in row["options"]])
        pred, pred_norm = int(scores.argmax()), int(normalized.argmax())
        results.append(dict(id=row["id"], gold=row["gold"], pred=pred, pred_norm=pred_norm,
                            correct=int(pred == row["gold"]), correct_norm=int(pred_norm == row["gold"]),
                            loglikelihood=json.dumps(scores.tolist()),
                            continuation_tokens=json.dumps(counts[offset:offset+size].tolist())))
        offset += size
    df = pd.DataFrame(results)
    df.to_csv(folder / f"{name}_questions.csv", index=False)
    result = dict(n=len(df), accuracy_pct=100*float(df.correct.mean()),
                  accuracy_norm_pct=100*float(df.correct_norm.mean()), boundary_merges=boundary_merges)
    print(name, result, flush=True)
    return result


def evaluate_wiki(model, tokenizer, ids, a, folder):
    rows = []
    windows = list(wiki_windows(ids, a.context, a.stride))
    for group in batch_chunks(windows, a.batch_size):
        nll, counts = continuation_nll(model, [s[0] for s in group], [s[1] for s in group],
                                       tokenizer.pad_token_id, a.logit_chunk)
        for s, loss, count in zip(group, nll, counts):
            assert count == len(s[0]) - s[1]
            rows.append(dict(end_token=s[2], n_tokens=int(count), nll=float(loss)))
    df = pd.DataFrame(rows)
    df.to_csv(folder / "wikitext_windows.csv", index=False)
    n = int(df.n_tokens.sum())
    assert n == len(ids) - 1, f"Incorrect token count: {n} != {len(ids)-1}"
    mean = float(df.nll.sum() / n)
    result = dict(n_tokens=n, nll_per_token=mean, perplexity=math.exp(mean))
    print("wikitext", result, flush=True)
    return result


@torch.inference_mode()
def collect_probes(model, tokenizer, probes, a, reference=None):
    net = core(model)
    device = next(net.parameters()).device
    layers = len(net.model.layers)
    all_h = {k: [] for k in range(layers)}
    dense_z = []
    kl = []
    offset = 0
    for group in batch_chunks(probes, a.batch_size):
        ids, mask, lens = padded([r["input_ids"] for r in group], tokenizer.pad_token_id, device)
        b = torch.arange(len(group), device=device)
        last = lens - 1
        hooks = []
        def hook(k):
            def capture(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                all_h[k].append(h[b, last].float().cpu())
            return capture
        for k, layer in enumerate(net.model.layers):
            hooks.append(layer.register_forward_hook(hook(k)))
        try:
            s = net.model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                          return_dict=True).last_hidden_state
            z = net.lm_head(s[b, last]).float()
            if reference is None:
                dense_z.append(z.to(torch.bfloat16).cpu())
            else:
                ref_z = reference["logits"][offset:offset+len(group)].to(device).float()
                kl.extend(F.kl_div(F.log_softmax(z, -1), F.softmax(ref_z, -1),
                                   reduction="none").sum(-1).clamp_min(0).cpu().tolist())
        finally:
            for handle in hooks:
                handle.remove()
        offset += len(group)
    result = dict(hidden={k: torch.cat(v) for k, v in all_h.items()})
    if reference is None:
        result["logits"] = torch.cat(dense_z)
    else:
        result["kl"] = kl
    return result


def shift_summary(model, tokenizer, probes, a, folder, name, reference=None):
    states = collect_probes(model, tokenizer, probes, a, reference)
    if reference is None:
        rows = [dict(layer=k, **{metric: 0.0 for metric in LAYER_METRICS}) for k in states["hidden"]]
        kl = [0.0] * len(probes)
    else:
        rows = [dict(layer=k, **score_metrics(reference["hidden"][k], h))
                for k, h in states["hidden"].items()]
        kl = states["kl"]
    df = pd.DataFrame(rows)
    df.to_csv(folder / f"{name}_layer_shift.csv", index=False)
    pd.DataFrame({"id": [r["id"] for r in probes], "output_kl": kl}).to_csv(
        folder / f"{name}_probe_kl.csv", index=False)
    summary = dict(n_probes=len(probes), output_kl=float(np.mean(kl)),
                   **{metric: float(df[metric].mean()) for metric in LAYER_METRICS})
    print(name, "shift", summary, flush=True)
    return summary, states if reference is None else None


def load_model(arm, mask, training):
    seed()
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    m.config.use_cache = False
    if arm != "dense":
        m = prune(m, mask)
    m = m.cuda()
    if arm in ("standard_ft", "fisher_ft"):
        m = PeftModel.from_pretrained(m, training / ARM_FOLDERS[arm] / "adapter", is_trainable=False)
    return m.eval()


def paired_stats(a_rows, b_rows, column, seed_value=42):
    a_id = a_rows.set_index("id")
    b_id = b_rows.set_index("id")
    assert a_id.index.is_unique and b_id.index.is_unique and set(a_id.index) == set(b_id.index)
    diff = b_id.loc[a_id.index, column].to_numpy() - a_id[column].to_numpy()
    rng = np.random.default_rng(seed_value)
    # Preserve MMLU subject proportions; other tasks use paired IID bootstrap.
    strata = ([np.flatnonzero(a_id.subject.to_numpy() == sub) for sub in a_id.subject.unique()]
              if "subject" in a_id else [np.arange(len(diff))])
    boot = np.array([100 * diff[np.concatenate([
        rng.choice(g, len(g), replace=True) for g in strata
    ])].mean() for _ in range(3000)])
    w, l = int((diff == 1).sum()), int((diff == -1).sum())
    return dict(n=len(diff), gain_pp=float(100*diff.mean()),
                ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
                mcnemar_p=float(binomtest(w, w+l, .5).pvalue) if w+l else 1.0)


def summarize(a):
    rows = []
    for arm in ARM_FOLDERS:
        path = a.out / arm / "summary.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        row = dict(arm=arm, mmlu_accuracy_pct=r["mmlu"]["accuracy_pct"])
        row.update({f"mmlu_{k}": r["mmlu"][k] for k in LAYER_METRICS + ["output_kl", "choice_fisher_shift"]})
        for name in ("hellaswag", "piqa"):
            for k in ("accuracy_pct", "accuracy_norm_pct"):
                row[f"{name}_{k}"] = r[name][k]
        row["wikitext_perplexity"] = r["wikitext"]["perplexity"]
        row["wikitext_nll_per_token"] = r["wikitext"]["nll_per_token"]
        for name in TASKS:
            for k in LAYER_METRICS + ["output_kl"]:
                row[f"{name}_{k}"] = r["shift"][name][k]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "comparison.csv", index=False)
    if len(df) != len(ARM_FOLDERS):
        return
    paired = []
    for baseline, target in [("dense", "pruned"), ("dense", "standard_ft"),
                             ("dense", "fisher_ft"), ("pruned", "standard_ft"),
                             ("pruned", "fisher_ft"), ("standard_ft", "fisher_ft")]:
        for name in ("hellaswag", "piqa", "mmlu"):
            if name == "mmlu":
                first = pd.read_csv(a.training / ARM_FOLDERS[baseline] / "questions.csv")
                second = pd.read_csv(a.training / ARM_FOLDERS[target] / "questions.csv")
                columns = ["correct"]
            else:
                first = pd.read_csv(a.out / baseline / f"{name}_questions.csv")
                second = pd.read_csv(a.out / target / f"{name}_questions.csv")
                columns = ["correct", "correct_norm"]
            for col in columns:
                paired.append(dict(baseline=baseline, target=target, task=name, metric=col,
                                   **paired_stats(first, second, col)))
    pd.DataFrame(paired).to_csv(a.out / "paired_accuracy.csv", index=False)
    by_arm = df.set_index("arm")
    base = by_arm.loc["standard_ft"]
    fisher = by_arm.loc["fisher_ft"]
    delta = (fisher - base).rename("fisher_minus_standard").to_frame()
    delta.to_csv(a.out / "fisher_vs_standard.csv")
    deltas = []
    for baseline, target in [("dense", "pruned"), ("dense", "standard_ft"),
                             ("dense", "fisher_ft"), ("pruned", "standard_ft"),
                             ("pruned", "fisher_ft"), ("standard_ft", "fisher_ft")]:
        first, second = by_arm.loc[baseline], by_arm.loc[target]
        row = dict(baseline=baseline, target=target, **(second - first).to_dict())
        row["wikitext_ppl_relative_change_pct"] = 100 * (
            second["wikitext_perplexity"] / first["wikitext_perplexity"] - 1)
        deltas.append(row)
    pd.DataFrame(deltas).to_csv(a.out / "performance_deltas.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#74869b", "#bb8a62", "#437cba", "#2c986e"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, key, label in zip(axes.ravel(),
        ["mmlu_accuracy_pct", "hellaswag_accuracy_norm_pct", "piqa_accuracy_norm_pct", "wikitext_perplexity"],
        ["MMLU accuracy (%) ↑", "HellaSwag normalized accuracy (%) ↑",
         "PIQA normalized accuracy (%) ↑", "WikiText token PPL ↓"]):
        bars = ax.bar(df.arm, df[key], color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=2)
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_ylim(0, max(df[key])*1.17 + .01)
    fig.tight_layout()
    fig.savefig(a.out / "performance.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(4)
    for i, arm in enumerate(df.arm):
        ax.bar(x + (i-1.5)*.2, [by_arm.loc[arm, f"{task}_nmse"] for task in ["mmlu"] + TASKS],
               .2, label=arm, color=colors[i])
    ax.set_xticks(x, ["MMLU", "HellaSwag", "PIQA", "WikiText"])
    ax.set_ylabel("Mean layer NMSE vs dense (↓)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out / "shift_nmse.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--training", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hellaswag-limit", type=int, default=1000, help="0 = full validation")
    p.add_argument("--piqa-limit", type=int, default=0, help="0 = full validation")
    p.add_argument("--wiki-max-tokens", type=int, default=0, help="0 = full test split")
    p.add_argument("--shift-limit", type=int, default=256)
    p.add_argument("--wiki-shift-context", type=int, default=128)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--logit-chunk", type=int, default=32)
    a = p.parse_args()
    assert a.hellaswag_limit >= 0 and a.piqa_limit >= 0 and a.wiki_max_tokens >= 0
    assert a.shift_limit >= 2 and a.wiki_shift_context >= 2
    assert 0 < a.stride < a.context and a.batch_size > 0 and a.logit_chunk > 0
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # Layer SVDs are CPU-bound; excessive BLAS threads can be much slower.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.inputs, "rt") as f:
        archive = json.load(f)
    mask = archive["masks"]["repo_group_matched"]
    assert len(mask) == 28 and all(len(k) == len(set(k)) == 7168 and min(k) >= 0 and max(k) < 8960 for k in mask)
    assert len(archive["test"]) == 600
    cfg = json.loads((a.training / "config.json").read_text())
    expected = dict(model_revision=REV, steps=400, test_limit=600, seed=42,
                    lr=2e-4, rank=16, alpha=32, kd_weight=.25, temperature=2., shift_weight=.1,
                    inputs_sha256=sha_file(a.inputs))
    assert all(cfg.get(k) == v for k, v in expected.items()), "Training configuration differs from Fresh400"
    source = {}
    for arm, rel in ARM_FOLDERS.items():
        folder = a.training / rel
        source[arm] = {"summary_sha256": sha_file(folder / "summary.json")}
        if arm.endswith("_ft"):
            history = pd.read_csv(folder / "training.csv")
            assert int(history.step.iloc[-1]) == 400, "Incomplete recovery"
            adapter = folder / "adapter"
            source[arm]["adapter"] = {f.name: sha_file(f) for f in sorted(adapter.iterdir()) if f.is_file()}
            assert any(n in source[arm]["adapter"] for n in ("adapter_model.safetensors", "adapter_model.bin"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    manifest = make_manifest(a, tokenizer)
    lock_json(a.out / "eval_config.json", dict(
        manifest_sha256=sha_file(a.out / "eval_manifest.json.gz"), sources=source,
        inputs_sha256=sha_file(a.inputs), context=a.context, stride=a.stride,
        batch_size=a.batch_size, logit_chunk=a.logit_chunk, model_revision=REV,
        mask_sha256=hashlib.sha256(json.dumps(mask).encode()).hexdigest(),
        torch_version=torch.__version__,
    ))
    if all((a.out / arm / "summary.json").exists() for arm in ARM_FOLDERS):
        summarize(a)
        return
    references = {}
    for arm, rel in ARM_FOLDERS.items():
        folder = a.out / arm
        folder.mkdir(exist_ok=True)
        done = (folder / "summary.json").exists()
        if done and arm != "dense":
            continue
        print("\n=== Evaluating", arm, "===", flush=True)
        model = load_model(arm, mask, a.training)
        if not done:
            result = dict(mmlu=json.loads((a.training / rel / "summary.json").read_text()), shift={})
            for name in ("hellaswag", "piqa"):
                result[name] = evaluate_mc(model, tokenizer, manifest["choices"][name], a, folder, name)
            result["wikitext"] = evaluate_wiki(model, tokenizer, manifest["wiki_ids"], a, folder)
        for name in TASKS:
            shift, ref = shift_summary(model, tokenizer, manifest["probes"][name], a, folder, name,
                                       references.get(name))
            if arm == "dense":
                references[name] = ref
            if not done:
                result["shift"][name] = shift
        if not done:
            write_json(folder / "summary.json", result)
            summarize(a)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summarize(a)
    print("Completed:", a.out / "comparison.csv", flush=True)


if __name__ == "__main__":
    main()
