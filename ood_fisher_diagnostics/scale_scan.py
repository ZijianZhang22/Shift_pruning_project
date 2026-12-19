"""Inference-only LoRA scaling sweep on the exact original evaluation samples."""
import argparse
import copy
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from peft.tuners.lora.layer import LoraLayer

from common import E, R, locked, read, verify_adapter

ARMS = ["standard_ft", "fisher_ft"]


def scale_key(s):
    return ("%.6f" % s).rstrip("0").rstrip(".").replace(".", "p")


def set_adapter_scale(model, scales, factor):
    # Always multiply the originally loaded alpha/r scale, never the previous factor.
    for module, initial in scales:
        module.scaling["default"] = initial * factor
        assert np.isclose(module.scaling["default"], initial * factor)


def original_scales(model):
    scales = [(module, float(module.scaling["default"]))
              for module in model.modules()
              if isinstance(module, LoraLayer) and "default" in module.scaling]
    assert len(scales) == 28*5, f"Expected 140 LoRA modules, found {len(scales)}"
    return scales


@torch.inference_mode()
def mmlu_accuracy(model, tok, test, ref, folder):
    # Preserve original MMLU single-prompt, A/B/C/D last-token evaluation.
    ids = [tok.encode(" " + x, add_special_tokens=False) for x in "ABCD"]
    assert all(len(v) == 1 for v in ids)
    choice = torch.tensor([v[0] for v in ids], device="cuda")
    results = []
    for i, row in enumerate(test):
        z, _ = R.forward(model, row)
        logits = z[choice]
        pred = int(logits.argmax())
        refc = ref["logits"][i, choice.cpu()].float().cuda()
        results.append(dict(id=row["id"], subject=row["subject"], domain=row["domain"],
                            answer=row["answer"], prediction=pred, correct=int(pred==row["answer"]),
                            choice_kl=float(R.ckl(logits, refc))))
    df = pd.DataFrame(results)
    df.to_csv(folder / "mmlu_questions.csv", index=False)
    return dict(accuracy_pct=100*float(df.correct.mean()), choice_kl=float(df.choice_kl.mean()))


def flatten(arm, scale, summary):
    row = dict(adapter=arm, scale=scale, mmlu_accuracy_pct=summary["mmlu"]["accuracy_pct"])
    for metric in E.LAYER_METRICS + ["output_kl"]:
        row[f"mmlu_{metric}"] = summary["mmlu"][metric]
    for task in ("hellaswag", "piqa"):
        for metric in ("accuracy_pct", "accuracy_norm_pct"):
            row[f"{task}_{metric}"] = summary[task][metric]
    for metric in ("perplexity", "nll_per_token"):
        row[f"wikitext_{metric}"] = summary["wikitext"][metric]
    for task in E.TASKS:
        for metric in E.LAYER_METRICS + ["output_kl"]:
            row[f"{task}_{metric}"] = summary["shift"][task][metric]
    return row


def folder_for(a, arm, scale):
    return a.out / f"{arm}_scale_{scale_key(scale)}"


def questions(a, arm, scale, task):
    if scale in (0., 1.):
        use = "pruned" if scale == 0. else arm
        if task == "mmlu":
            return pd.read_csv(a.original / "mmlu" / E.ARM_FOLDERS[use] / "questions.csv")
        return pd.read_csv(a.original / "ood" / use / f"{task}_questions.csv")
    return pd.read_csv(folder_for(a, arm, scale) / f"{task}_questions.csv")


def summarize(a):
    rows, paired = [], []
    original = a.original / "ood"
    for arm in a.arms:
        for scale in [0., *a.scales, 1.]:
            if scale == 0.:
                path = original / "pruned" / "summary.json"
            elif scale == 1.:
                path = original / arm / "summary.json"
            else:
                path = folder_for(a, arm, scale) / "summary.json"
                if not path.exists():
                    continue
            rows.append(flatten(arm, scale, read(path)))
            if scale in (0., 1.):
                continue
            for endpoint in (0., 1.):
                for task in ("mmlu", "hellaswag", "piqa"):
                    x, y = questions(a, arm, endpoint, task), questions(a, arm, scale, task)
                    for metric in (["correct"] if task == "mmlu" else ["correct", "correct_norm"]):
                        paired.append(dict(adapter=arm, baseline_scale=endpoint, target_scale=scale,
                                           task=task, metric=metric, **E.paired_stats(x,y,metric)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "scale_comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(a.out / "scale_paired_accuracy.csv", index=False)
    if len(df) != len(a.arms)*(len(a.scales)+2):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for ax,(key,title) in zip(axes.ravel(), [
        ("mmlu_accuracy_pct","MMLU accuracy (%) ↑"),
        ("hellaswag_accuracy_norm_pct","HellaSwag normalized accuracy (%) ↑"),
        ("piqa_accuracy_norm_pct","PIQA normalized accuracy (%) ↑"),
        ("wikitext_perplexity","WikiText token PPL ↓")]):
        for arm,g in df.groupby("adapter",sort=False):
            ax.plot(g.scale,g[key],"o-",label=arm)
        ax.set_title(title);ax.set_xlabel("Adapter strength");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.out/"scale_performance.png",dpi=180);plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    for ax,task in zip(axes.ravel(),["mmlu"]+E.TASKS):
        for arm,g in df.groupby("adapter",sort=False):
            ax.plot(g.scale,g[f"{task}_nmse"],"o-",label=arm)
        ax.set_title(task+" NMSE vs dense");ax.set_xlabel("Adapter strength");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(a.out/"scale_nmse.png",dpi=180);plt.close(fig)
    print("Complete:",a.out/"scale_comparison.csv",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/ood_fisher_diagnostics_run/scales"))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--scales",nargs="+",type=float,default=[.25,.5,.75])
    a=p.parse_args()
    a.original=a.original.resolve();a.out=a.out.resolve()
    assert a.original!=a.out and a.original not in a.out.parents
    assert len(set(a.arms))==len(a.arms)
    a.scales=sorted(set(a.scales));assert a.scales and all(0<s<1 for s in a.scales)
    assert len({scale_key(s) for s in a.scales})==len(a.scales)
    archive,mask,manifest,ev=locked(a.original)
    for name in ("context","stride","batch_size","logit_chunk"):
        setattr(a,name,ev[name])
    a.out.mkdir(parents=True,exist_ok=True)
    E.lock_json(a.out/"scale_config.json",dict(
        eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"),
        manifest_sha256=ev["manifest_sha256"],mask_sha256=ev["mask_sha256"],
        inputs_sha256=ev["inputs_sha256"],scales=a.scales,arms=a.arms,
        adapters={arm:verify_adapter(a.original,ev,arm) for arm in a.arms},
        torch_version=torch.__version__))
    if all((folder_for(a,arm,s)/"summary.json").exists() for arm in a.arms for s in a.scales):
        summarize(a);return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(min(8,torch.get_num_threads()))
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    # MMLU uses the original single-prompt evaluation shape; OOD uses locked batch size.
    ma=copy.copy(a);ma.batch_size=1
    print("Collecting dense reference states on the existing locked probes.",flush=True)
    dense=E.load_model("dense",mask,a.original/"mmlu")
    refs={task:E.collect_probes(dense,tok,manifest["probes"][task],a) for task in E.TASKS}
    refs["mmlu"]=E.collect_probes(dense,tok,archive["test"],ma)
    del dense;gc.collect();torch.cuda.empty_cache()
    for arm in a.arms:
        pending=[s for s in a.scales if not (folder_for(a,arm,s)/"summary.json").exists()]
        if not pending:continue
        model=E.load_model(arm,mask,a.original/"mmlu")
        scales=original_scales(model)
        for s in pending:
            print("\n=== Adapter",arm,"scale",s,"===",flush=True)
            set_adapter_scale(model,scales,s)
            folder=folder_for(a,arm,s);folder.mkdir(exist_ok=True)
            result=dict(mmlu=mmlu_accuracy(model,tok,archive["test"],refs["mmlu"],folder),shift={})
            mshift,_=E.shift_summary(model,tok,archive["test"],ma,folder,"mmlu",refs["mmlu"])
            result["mmlu"].update({k:v for k,v in mshift.items() if k!="n_probes"})
            for task in ("hellaswag","piqa"):
                result[task]=E.evaluate_mc(model,tok,manifest["choices"][task],a,folder,task)
            result["wikitext"]=E.evaluate_wiki(model,tok,manifest["wiki_ids"],a,folder)
            for task in E.TASKS:
                result["shift"][task],_=E.shift_summary(model,tok,manifest["probes"][task],a,folder,task,refs[task])
            E.write_json(folder/"summary.json",result)
            summarize(a)
        set_adapter_scale(model,scales,1.)
        del model;gc.collect();torch.cuda.empty_cache()
    summarize(a)


if __name__=="__main__":main()
