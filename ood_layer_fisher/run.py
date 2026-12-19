"""Controlled layer-location Fisher ablation; reuse original baselines and OOD manifest."""
import argparse
import gc
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"ood_fisher_diagnostics"))
from common import E,R,locked,read

GROUPS={"shallow":[0,2,4,6],"middle":[10,12,14,16],"deep":[21,23,25,27]}
BASES=["dense","pruned","standard_ft","fisher_ft"]
REGIONS={"0–6":range(0,7),"7–13":range(7,14),"14–20":range(14,21),"21–27":range(21,28)}


def arm_name(group):return "fisher_"+group


def train_folder(a,arm):
    if arm in BASES:return a.original/"mmlu"/E.ARM_FOLDERS[arm]
    return a.out/"training"/arm/"repo_group_matched"/"fisher"


def eval_folder(a,arm):
    return (a.original/"ood" if arm in BASES else a.out/"ood")/arm


def copy_baselines(a,train_out):
    for arm in BASES[:3]:
        rel=E.ARM_FOLDERS[arm];src=a.original/"mmlu"/rel;dst=train_out/rel
        dst.mkdir(parents=True,exist_ok=True)
        for name in ("summary.json","questions.csv","layer_shift.csv","domain_accuracy.csv"):
            if not (src/name).exists():continue
            if (dst/name).exists():
                assert E.sha_file(src/name)==E.sha_file(dst/name),f"Baseline copy differs: {dst/name}"
            else:shutil.copyfile(src/name,dst/name)


def verify_train(a,group):
    arm=arm_name(group);tr=train_folder(a,arm)
    cfg=read(a.out/"training"/arm/"config.json")
    expected=dict(read(a.original/"mmlu/config.json"),train_layers=GROUPS[group])
    assert cfg==expected,f"Unexpected training settings {arm}"
    assert int(pd.read_csv(tr/"training.csv").step.iloc[-1])==400
    adapter={f.name:E.sha_file(f) for f in sorted((tr/"adapter").iterdir()) if f.is_file()}
    assert "adapter_model.safetensors" in adapter or "adapter_model.bin" in adapter
    return dict(adapter=adapter,summary_sha256=E.sha_file(tr/"summary.json"),
                questions_sha256=E.sha_file(tr/"questions.csv"))


def train(a):
    for group in a.groups:
        arm=arm_name(group);dst=a.out/"training"/arm
        copy_baselines(a,dst)
        if not (train_folder(a,arm)/"summary.json").exists():
            cmd=[sys.executable,str(HERE/"train_layers.py"),
                 "--inputs",str(a.original/"repo_matched_inputs.json.gz"),"--out",str(dst),
                 "--stage","custom","--masks","repo_group_matched","--steps","400",
                 "--test-limit","600","--train-layers",*map(str,GROUPS[group])]
            print("Training",arm,"layers",GROUPS[group],flush=True)
            subprocess.run(cmd,cwd=ROOT,check=True)
        else:print("Reusing completed",arm,flush=True)
        verify_train(a,group)


def flatten(arm,r):
    layers=R.LAYERS if arm=="fisher_ft" else GROUPS[arm.removeprefix("fisher_")] if arm not in BASES else []
    row=dict(arm=arm,constrained_layers=";".join(map(str,layers)),n_constrained=len(layers),
             mmlu_accuracy_pct=r["mmlu"]["accuracy_pct"])
    row.update({f"mmlu_{k}":r["mmlu"][k] for k in E.LAYER_METRICS+["output_kl","choice_fisher_shift"]})
    for task in ("hellaswag","piqa"):
        for k in ("accuracy_pct","accuracy_norm_pct"):row[f"{task}_{k}"]=r[task][k]
    for k in ("perplexity","nll_per_token"):row[f"wikitext_{k}"]=r["wikitext"][k]
    for task in E.TASKS:
        for k in E.LAYER_METRICS+["output_kl"]:row[f"{task}_{k}"]=r["shift"][task][k]
    return row


def paired(a,base,target):
    rows=[]
    for task in ("mmlu","hellaswag","piqa"):
        if task=="mmlu":
            x=pd.read_csv(train_folder(a,base)/"questions.csv")
            y=pd.read_csv(train_folder(a,target)/"questions.csv")
            cols=["correct"]
        else:
            x=pd.read_csv(eval_folder(a,base)/f"{task}_questions.csv")
            y=pd.read_csv(eval_folder(a,target)/f"{task}_questions.csv")
            cols=["correct","correct_norm"]
        for k in cols:
            rows.append(dict(baseline=base,target=target,task=task,metric=k,**E.paired_stats(x,y,k)))
    return rows


def ppl_compare(a,base,target):
    x=pd.read_csv(eval_folder(a,base)/"wikitext_windows.csv")
    y=pd.read_csv(eval_folder(a,target)/"wikitext_windows.csv")
    assert x.end_token.equals(y.end_token) and x.n_tokens.equals(y.n_tokens)
    n=x.n_tokens.to_numpy();d=y.nll.to_numpy()-x.nll.to_numpy()
    delta=float(d.sum()/n.sum());rng=np.random.default_rng(42)
    boot=[]
    for _ in range(3000):
        starts=rng.integers(0,len(d),math.ceil(len(d)/16))
        idx=((starts[:,None]+np.arange(16))%len(d)).ravel()[:len(d)]
        boot.append(d[idx].sum()/n[idx].sum())
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(baseline=base,target=target,n_tokens=int(n.sum()),delta_nll=delta,
                relative_ppl_change_pct=100*math.expm1(delta),ci_low_pct=100*math.expm1(lo),
                ci_high_pct=100*math.expm1(hi),block_windows=16)


def region_summary(a,arms):
    rows=[];profiles=[]
    for arm in arms:
        for task in ["mmlu"]+E.TASKS:
            path=train_folder(a,arm)/"layer_shift.csv" if task=="mmlu" else eval_folder(a,arm)/f"{task}_layer_shift.csv"
            layer=pd.read_csv(path).set_index("layer")
            assert set(layer.index)==set(range(28))
            for name,idx in REGIONS.items():
                rows.append(dict(arm=arm,task=task,region=name,**layer.loc[list(idx),E.LAYER_METRICS].mean().to_dict()))
            z=layer[E.LAYER_METRICS].reset_index();z.insert(0,"task",task);z.insert(0,"arm",arm);profiles.append(z)
    return pd.DataFrame(rows),pd.concat(profiles,ignore_index=True)


def summarize(a):
    out=a.out/"ood";out.mkdir(exist_ok=True)
    desired=BASES+[arm_name(g) for g in a.groups]
    arms=[arm for arm in desired if (eval_folder(a,arm)/"summary.json").exists()]
    df=pd.DataFrame([flatten(arm,read(eval_folder(a,arm)/"summary.json")) for arm in arms])
    df.to_csv(out/"comparison.csv",index=False)
    if len(arms)!=len(desired):return
    pairs=[(base,arm) for i,arm in enumerate(arms[4:]) for base in BASES+arms[4:4+i]]
    acc=[];ppl=[]
    for base,target in pairs:
        acc.extend(paired(a,base,target));ppl.append(ppl_compare(a,base,target))
    pd.DataFrame(acc).to_csv(out/"paired_accuracy.csv",index=False)
    pd.DataFrame(ppl).to_csv(out/"paired_ppl.csv",index=False)
    regions,profile=region_summary(a,arms)
    regions.to_csv(out/"region_shift.csv",index=False)
    profile.to_csv(out/"all_layer_profiles.csv",index=False)
    values=df.drop(columns=["constrained_layers","n_constrained"]).set_index("arm")
    for base in ("standard_ft","fisher_ft"):
        values.subtract(values.loc[base]).to_csv(out/f"delta_vs_{base}.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels={"dense":"Dense","pruned":"Pruned","standard_ft":"Standard FT","fisher_ft":"Uniform Fisher",
            **{arm_name(g):g.capitalize()+" Fisher" for g in a.groups}}
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,(key,label) in zip(axes.ravel(),[
        ("mmlu_accuracy_pct","MMLU (%)"),("hellaswag_accuracy_norm_pct","HellaSwag (%)"),
        ("piqa_accuracy_norm_pct","PIQA (%)"),("wikitext_perplexity","WikiText PPL")]):
        bars=ax.bar([labels[x] for x in arms],df[key])
        ax.bar_label(bars,fmt="%.2f",padding=3);ax.set_title(label)
        ax.tick_params(axis="x",labelrotation=25);ax.set_ylim(0,max(df[key])*1.18)
    fig.tight_layout();fig.savefig(out/"layer_group_performance.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,task in zip(axes.ravel(),["mmlu"]+E.TASKS):
        for arm in arms[1:]:
            z=profile[(profile.arm==arm)&(profile.task==task)]
            ax.plot(z.layer,z.nmse,label=labels[arm])
        ax.set_title(task+" NMSE vs dense");ax.set_xlabel("Layer (zero-based)");ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"layer_group_profiles.png",dpi=180);plt.close(fig)
    print("Complete:",out/"comparison.csv",flush=True)


def evaluate(a,mask,manifest,ev):
    out=a.out/"ood";out.mkdir(exist_ok=True)
    for name in ("context","stride","batch_size","logit_chunk"):setattr(a,name,ev[name])
    E.lock_json(out/"new_adapters.json",{arm_name(g):verify_train(a,g) for g in a.groups})
    pending=[g for g in a.groups if not (eval_folder(a,arm_name(g))/"summary.json").exists()]
    if not pending:summarize(a);return
    torch.set_num_threads(min(8,torch.get_num_threads()))
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    dense=E.load_model("dense",mask,a.original/"mmlu")
    refs={task:E.collect_probes(dense,tok,manifest["probes"][task],a) for task in E.TASKS}
    del dense;gc.collect();torch.cuda.empty_cache()
    for group in pending:
        arm=arm_name(group);print("=== Evaluating",arm,"===",flush=True)
        folder=eval_folder(a,arm);folder.mkdir(exist_ok=True)
        model=E.load_model("fisher_ft",mask,a.out/"training"/arm)
        result=dict(mmlu=read(train_folder(a,arm)/"summary.json"),shift={})
        for task in ("hellaswag","piqa"):
            result[task]=E.evaluate_mc(model,tok,manifest["choices"][task],a,folder,task)
        result["wikitext"]=E.evaluate_wiki(model,tok,manifest["wiki_ids"],a,folder)
        for task in E.TASKS:
            result["shift"][task],_=E.shift_summary(model,tok,manifest["probes"][task],a,folder,task,refs[task])
        E.write_json(folder/"summary.json",result)
        del model;gc.collect();torch.cuda.empty_cache()
        summarize(a)
    summarize(a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/ood_layer_fisher_run"))
    p.add_argument("--groups",choices=list(GROUPS),nargs="+",default=["shallow","deep"])
    p.add_argument("--stage",choices=["all","train","eval","check"],default="all")
    a=p.parse_args()
    a.original=a.original.resolve();a.out=a.out.resolve()
    assert a.original!=a.out and a.original not in a.out.parents
    assert len(a.groups)==len(set(a.groups))
    archive,mask,manifest,ev=locked(a.original)
    a.out.mkdir(parents=True,exist_ok=True)
    E.lock_json(a.out/"run_config.json",dict(
        original_training_config_sha256=E.sha_file(a.original/"mmlu/config.json"),
        original_eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"),
        inputs_sha256=ev["inputs_sha256"],mask_sha256=ev["mask_sha256"],
        manifest_sha256=ev["manifest_sha256"],groups={g:GROUPS[g] for g in a.groups},
        fisher_source="mmlu_choice_ce",lambda_value=.1,torch_version=torch.__version__))
    print("Verified original inputs and mask. New layer arms",a.groups,flush=True)
    if a.stage=="check":return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if a.stage in ("all","train"):train(a)
    if a.stage in ("all","eval"):evaluate(a,mask,manifest,ev)


if __name__=="__main__":main()
