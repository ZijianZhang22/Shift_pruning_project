"""One new LM-Fisher recovery arm; identical MMLU recovery, swap only Fisher source."""
import argparse
import gc
import gzip
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ood_fisher_diagnostics"))
from common import E, R, locked, read

N = 128
CONTEXT = 128
LAYERS = R.LAYERS
NEW = "lm_fisher_ft"


def calibration(a, manifest, ev, tok):
    """Use the original WikiText dataset revision, independent TRAIN split."""
    path = a.out / "lm_calibration.json"
    meta = manifest["revisions"]["wikitext"]
    spec = dict(repo=meta["repo"], revision=meta["revision"], config=meta["config"],
                split="train", objective="next_token_ce", n=N, context=CONTEXT,
                seed=45, model_revision=R.REV)
    if path.exists():
        saved=read(path)
        assert saved["spec"]==spec
        return saved["rows"]
    # Respect the previously locked training-side data if it was generated.
    d=a.diagnostics
    if (d/"calibration_manifest.json.gz").exists() and (d/"gradient_config.json").exists():
        dc=read(d/"gradient_config.json")
        assert dc["manifest_sha256"]==ev["manifest_sha256"] and dc["inputs_sha256"]==ev["inputs_sha256"]
        assert dc["calibration_sha256"]==E.sha_file(d/"calibration_manifest.json.gz")
        with gzip.open(d/"calibration_manifest.json.gz","rt") as f:
            data=json.load(f)
        assert data["spec"]["model_revision"]==R.REV and data["spec"]["ood_revisions"]["wikitext"]==meta
        if data["spec"]["n"]==N and data["spec"]["wiki_context"]==CONTEXT:
            rows=data["tasks"]["wikitext"]
            assert len(rows)==N and all(len(r["input_ids"])==CONTEXT for r in rows)
            E.write_json(path,dict(spec=spec,rows=rows))
            return rows
    ds=load_dataset(meta["repo"],meta["config"],split="train",revision=meta["revision"])
    tokens=tok.encode("\n\n".join(ds["text"]),add_special_tokens=False)
    starts=np.arange(0,len(tokens)-CONTEXT,CONTEXT+1)
    chosen=np.sort(np.random.default_rng(45).choice(starts,N,replace=False))
    rows=[dict(id=f"train_token:{int(b)}",input_ids=tokens[int(b):int(b)+CONTEXT],
                next_token=int(tokens[int(b)+CONTEXT])) for b in chosen]
    E.write_json(path,dict(spec=spec,rows=rows))
    return rows


def compute_lm_fisher(a, manifest, ev):
    path=a.out/"lm_fisher_weights.npz"
    provenance=a.out/"lm_fisher_provenance.json"
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    rows=calibration(a,manifest,ev,tok)
    spec=dict(calibration_sha256=E.sha_file(a.out/"lm_calibration.json"),
              model_revision=R.REV,inputs_sha256=ev["inputs_sha256"],
              eval_manifest_sha256=ev["manifest_sha256"],layers=LAYERS,n=N)
    if path.exists() and provenance.exists():
        saved=read(provenance)
        assert all(saved[k]==v for k,v in spec.items()) and saved["weights_sha256"]==E.sha_file(path)
        print("Reusing LM Fisher weights",path,flush=True)
        return path
    # Reuse previously computed dense activation gradients only when matching all calibration records.
    cached=a.diagnostics/"wikitext_gradients.npz"
    d=a.diagnostics
    reuse=False
    if cached.exists() and (d/"gradient_config.json").exists() and (d/"calibration_manifest.json.gz").exists():
        dc=read(d/"gradient_config.json")
        assert dc["manifest_sha256"]==ev["manifest_sha256"] and dc["inputs_sha256"]==ev["inputs_sha256"]
        assert dc["calibration_sha256"]==E.sha_file(d/"calibration_manifest.json.gz")
        with gzip.open(d/"calibration_manifest.json.gz","rt") as f:
            calibration_data=json.load(f)
        reuse=(calibration_data["spec"]["model_revision"]==R.REV
               and calibration_data["spec"]["ood_revisions"]["wikitext"]==manifest["revisions"]["wikitext"]
               and calibration_data["tasks"]["wikitext"]==rows
               and dc["n"]==N and dc["wiki_context"]==CONTEXT)
    if reuse:
        with np.load(cached,allow_pickle=False) as raw:
            g=raw["gradients"][:,LAYERS,:]
        assert g.shape[0]==N and g.shape[1]==len(LAYERS) and np.isfinite(g).all()
        # Same accumulation order and normalization as the original Fisher estimator.
        fisher=torch.zeros(g.shape[1:],device="cuda",dtype=torch.float32)
        for i in range(N):fisher+=torch.from_numpy(g[i]).cuda().float().square()/N
        source=dict(mode="reused_gradient_diagnostics",gradient_cache_sha256=E.sha_file(cached))
        print("Reused exact 128 WikiText next-token gradients",flush=True)
    else:
        R.seed()
        dense=AutoModelForCausalLM.from_pretrained(R.MODEL,revision=R.REV,
                  torch_dtype=torch.bfloat16,attn_implementation="sdpa",low_cpu_mem_usage=True).cuda().eval()
        dense.config.use_cache=False
        for param in dense.parameters():param.requires_grad_(False)
        fisher=torch.zeros((len(LAYERS),dense.config.hidden_size),device="cuda",dtype=torch.float32)
        hook=dense.model.embed_tokens.register_forward_hook(lambda m,i,o:o.detach().requires_grad_(True))
        try:
            for i,row in enumerate(rows):
                with torch.enable_grad():
                    z,h=R.forward(dense,row,LAYERS,True)
                    loss=F.cross_entropy(z[None,:],torch.tensor([row["next_token"]],device="cuda"))
                    gs=torch.autograd.grad(loss,[h[k] for k in LAYERS])
                    for j,g in enumerate(gs):fisher[j]+=g[0,-1].detach().float().square()/N
                if (i+1)%16==0:print("LM Fisher calibration",i+1,N,flush=True)
        finally:hook.remove()
        del dense;gc.collect();torch.cuda.empty_cache()
        source=dict(mode="fresh_dense_gradient_calibration")
    fisher/=fisher.mean(dim=1,keepdim=True).clamp_min(1e-12)
    weights=fisher.cpu().numpy()
    assert np.isfinite(weights).all() and (weights>=0).all() and np.allclose(weights.mean(1),1,atol=1e-5)
    tmp=a.out/"lm_fisher_weights.tmp.npz"
    np.savez_compressed(tmp,layers=np.array(LAYERS),weights=weights)
    tmp.replace(path)
    E.write_json(provenance,dict(**spec,**source,weights_sha256=E.sha_file(path)))
    return path


def new_mmlu(a):
    return a.out/"mmlu"/"repo_group_matched"/"fisher"


def copy_baselines(a):
    for arm in ("dense","pruned","standard_ft"):
        rel=E.ARM_FOLDERS[arm]
        src=a.original/"mmlu"/rel
        dst=a.out/"mmlu"/rel
        dst.mkdir(parents=True,exist_ok=True)
        for name in ("summary.json","questions.csv","domain_accuracy.csv","layer_shift.csv"):
            if not (src/name).exists():continue
            if (dst/name).exists():
                assert E.sha_file(src/name)==E.sha_file(dst/name),f"Baseline source mismatch: {dst/name}"
            else:
                shutil.copyfile(src/name,dst/name)


def verify_training(a, weights):
    cfg=read(a.out/"mmlu/config.json")
    want=dict(read(a.original/"mmlu/config.json"),fisher_source="wikitext_train_next_token",
              lm_fisher_sha256=E.sha_file(weights))
    assert cfg==want,"Training settings differ beyond Fisher coefficients"
    tr=new_mmlu(a)
    assert int(pd.read_csv(tr/"training.csv").step.iloc[-1])==400
    adapter={f.name:E.sha_file(f) for f in sorted((tr/"adapter").iterdir()) if f.is_file()}
    assert "adapter_model.safetensors" in adapter or "adapter_model.bin" in adapter
    return dict(adapter=adapter,summary_sha256=E.sha_file(tr/"summary.json"),
                questions_sha256=E.sha_file(tr/"questions.csv"))


def train(a,weights):
    copy_baselines(a)
    if not (new_mmlu(a)/"summary.json").exists():
        subprocess.run([sys.executable,str(HERE/"train_lm.py"),
            "--inputs",str(a.original/"repo_matched_inputs.json.gz"),
            "--out",str(a.out/"mmlu"),"--stage","custom",
            "--masks","repo_group_matched","--steps","400","--test-limit","600",
            "--lm-fisher",str(weights)],cwd=ROOT,check=True)
    else:
        print("Reusing completed LM Fisher training",flush=True)
    return verify_training(a,weights)


def eval_folder(a,arm):
    return a.out/"ood"/NEW if arm==NEW else a.original/"ood"/arm


def mmlu_folder(a,arm):
    return new_mmlu(a) if arm==NEW else a.original/"mmlu"/E.ARM_FOLDERS[arm]


def flatten(arm,r):
    row=dict(arm=arm,mmlu_accuracy_pct=r["mmlu"]["accuracy_pct"])
    row.update({f"mmlu_{k}":r["mmlu"][k] for k in E.LAYER_METRICS+["output_kl","choice_fisher_shift"]})
    for task in ("hellaswag","piqa"):
        for k in ("accuracy_pct","accuracy_norm_pct"):row[f"{task}_{k}"]=r[task][k]
    for k in ("perplexity","nll_per_token"):row[f"wikitext_{k}"]=r["wikitext"][k]
    for task in E.TASKS:
        for k in E.LAYER_METRICS+["output_kl"]:row[f"{task}_{k}"]=r["shift"][task][k]
    return row


def paired_ppl(a,base):
    x=pd.read_csv(eval_folder(a,base)/"wikitext_windows.csv")
    y=pd.read_csv(eval_folder(a,NEW)/"wikitext_windows.csv")
    assert x.end_token.equals(y.end_token) and x.n_tokens.equals(y.n_tokens)
    n=x.n_tokens.to_numpy();d=y.nll.to_numpy()-x.nll.to_numpy()
    avg=float(d.sum()/n.sum());rng=np.random.default_rng(42)
    boot=[]
    for _ in range(3000):
        starts=rng.integers(0,len(d),math.ceil(len(d)/16))
        idx=((starts[:,None]+np.arange(16))%len(d)).ravel()[:len(d)]
        boot.append(d[idx].sum()/n[idx].sum())
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(baseline=base,target=NEW,delta_nll=avg,ppl_relative_change_pct=100*math.expm1(avg),
                ci_low_pct=100*math.expm1(lo),ci_high_pct=100*math.expm1(hi),n_tokens=int(n.sum()),
                block_windows=16)


def summarize(a):
    arms=["dense","pruned","standard_ft","fisher_ft",NEW]
    out=a.out/"ood"
    df=pd.DataFrame([flatten(arm,read(eval_folder(a,arm)/"summary.json")) for arm in arms])
    df["fisher_source"]=["none","none","none","mmlu_choice_ce","wikitext_next_token_ce"]
    df.to_csv(out/"comparison.csv",index=False)
    paired=[];ppl=[]
    for base in arms[:-1]:
        for task in ("mmlu","hellaswag","piqa"):
            if task=="mmlu":
                x=pd.read_csv(mmlu_folder(a,base)/"questions.csv")
                y=pd.read_csv(mmlu_folder(a,NEW)/"questions.csv")
                cols=["correct"]
            else:
                x=pd.read_csv(eval_folder(a,base)/f"{task}_questions.csv")
                y=pd.read_csv(eval_folder(a,NEW)/f"{task}_questions.csv")
                cols=["correct","correct_norm"]
            for k in cols:
                paired.append(dict(baseline=base,target=NEW,task=task,metric=k,**E.paired_stats(x,y,k)))
        ppl.append(paired_ppl(a,base))
    pd.DataFrame(paired).to_csv(out/"paired_accuracy.csv",index=False)
    pd.DataFrame(ppl).to_csv(out/"paired_ppl.csv",index=False)
    values=df.drop(columns="fisher_source").set_index("arm")
    for arm in ["standard_ft","fisher_ft"]:
        (values.loc[NEW]-values.loc[arm]).rename("lm_fisher_minus_"+arm).to_csv(out/f"delta_vs_{arm}.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(key,label) in zip(axes.ravel(),[
        ("mmlu_accuracy_pct","MMLU (%)"),("hellaswag_accuracy_norm_pct","HellaSwag (%)"),
        ("piqa_accuracy_norm_pct","PIQA (%)"),("wikitext_perplexity","WikiText PPL")]):
        bars=ax.bar(["Dense","Pruned","Standard FT","MMLU Fisher","LM Fisher"],df[key],
              color=["#74869b","#bb8a62","#437cba","#7d62bb","#2c986e"])
        ax.bar_label(bars,fmt="%.2f",padding=3);ax.set_title(label)
        ax.tick_params(axis="x",labelrotation=18);ax.set_ylim(0,max(df[key])*1.18)
    fig.tight_layout();fig.savefig(out/"performance.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for arm in arms[1:]:
        ax.plot(["MMLU","HellaSwag","PIQA","WikiText"],
                [values.loc[arm,f"{task}_nmse"] for task in ["mmlu"]+E.TASKS],
                "o-",label=arm)
    ax.set_ylabel("NMSE vs dense");ax.legend();fig.tight_layout()
    fig.savefig(out/"nmse.png",dpi=180);plt.close(fig)
    print("Complete:",out/"comparison.csv",flush=True)


def evaluate(a,mask,manifest,ev,weights):
    out=a.out/"ood";out.mkdir(exist_ok=True)
    for name in ("context","stride","batch_size","logit_chunk"):setattr(a,name,ev[name])
    E.lock_json(out/"eval_provenance.json",dict(original_eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"),
        manifest_sha256=ev["manifest_sha256"],new_training=verify_training(a,weights)))
    folder=eval_folder(a,NEW);folder.mkdir(exist_ok=True)
    if (folder/"summary.json").exists():
        summarize(a);return
    torch.set_num_threads(min(8,torch.get_num_threads()))
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    dense=E.load_model("dense",mask,a.original/"mmlu")
    refs={task:E.collect_probes(dense,tok,manifest["probes"][task],a) for task in E.TASKS}
    del dense;gc.collect();torch.cuda.empty_cache()
    model=E.load_model("fisher_ft",mask,a.out/"mmlu")
    result=dict(mmlu=read(new_mmlu(a)/"summary.json"),shift={})
    for task in ("hellaswag","piqa"):result[task]=E.evaluate_mc(model,tok,manifest["choices"][task],a,folder,task)
    result["wikitext"]=E.evaluate_wiki(model,tok,manifest["wiki_ids"],a,folder)
    for task in E.TASKS:result["shift"][task],_=E.shift_summary(model,tok,manifest["probes"][task],a,folder,task,refs[task])
    E.write_json(folder/"summary.json",result)
    del model;gc.collect();torch.cuda.empty_cache()
    summarize(a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/ood_lm_fisher_run"))
    p.add_argument("--diagnostics",type=Path,default=Path("/workspace/ood_fisher_diagnostics_run/gradients"))
    p.add_argument("--stage",choices=["all","train","eval"],default="all")
    a=p.parse_args()
    a.original=a.original.resolve();a.out=a.out.resolve();a.diagnostics=a.diagnostics.resolve()
    assert a.original!=a.out and a.original not in a.out.parents
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    archive,mask,manifest,ev=locked(a.original)
    a.out.mkdir(parents=True,exist_ok=True)
    E.lock_json(a.out/"run_config.json",dict(original_eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"),
        original_training_config_sha256=E.sha_file(a.original/"mmlu/config.json"),
        manifest_sha256=ev["manifest_sha256"],mask_sha256=ev["mask_sha256"],torch_version=torch.__version__))
    weights=compute_lm_fisher(a,manifest,ev)
    if a.stage in ("all","train"):train(a,weights)
    if a.stage in ("all","eval"):evaluate(a,mask,manifest,ev,weights)


if __name__=="__main__":main()
