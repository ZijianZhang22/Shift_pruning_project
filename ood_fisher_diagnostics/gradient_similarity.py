"""Dense-model gradient geometry on independent train/calibration examples. No weight updates."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

from common import E, R, locked

TASKS = ["mmlu","hellaswag","piqa","wikitext"]


def mc_prompt(question, options):
    return ("The following is a multiple-choice question. Choose the correct answer.\n\n"
            + question + "\n" + "\n".join(f"{c}. {v}" for c,v in zip("ABCD",options)) + "\nAnswer:")


def norm(text):
    return " ".join(text.lower().split())


def make_calibration(a,archive,manifest,tok):
    path=a.out/"calibration_manifest.json.gz"
    spec=dict(n=a.n,seed=42,wiki_context=a.wiki_context,model_revision=R.REV,
              mmlu_dataset_revision=R.DATA_REV,ood_revisions=manifest["revisions"])
    if path.exists():
        with gzip.open(path,"rt") as f: saved=json.load(f)
        assert saved["spec"]==spec, "Calibration configuration changed"
        return saved["tasks"]
    data={}
    # Match the exact first N recovery-training rows used for the original Fisher.
    ds=load_dataset("cais/mmlu","all",split="auxiliary_train",revision=R.DATA_REV)
    rows=[]
    for item in archive["mc"]["train"][:a.n]:
        r=ds[int(item["source_index"])]
        shift=(int(item["answer"])-int(r["answer"]))%4
        opts=list(r["choices"]);opts=opts[-shift:]+opts[:-shift] if shift else opts
        prompt=mc_prompt(r["question"],opts)
        ids=tok.encode(prompt,add_special_tokens=False)
        assert len(ids)==item["n_tokens"], "MMLU Fisher manifest token length mismatch"
        rows.append(dict(id=f"auxiliary_train:{item['source_index']}",input_ids=ids,answer=int(item["answer"]),n_choices=4))
    assert len(rows)==a.n
    data["mmlu"]=rows
    del ds
    for j,task in enumerate(["hellaswag","piqa"]):
        meta=manifest["revisions"][task]
        ds=load_dataset(meta["repo"],split="train",revision=meta["revision"])
        heldout={norm(row["prompt"]) for row in manifest["choices"][task]}
        used=set()
        rows=[]
        for i in np.random.default_rng(43+j).permutation(len(ds)):
            r=ds[int(i)]
            if task=="hellaswag":
                native=E.clean_hellaswag(r["activity_label"]+": "+r["ctx_a"]+" "+r["ctx_b"].capitalize())
                options=[E.clean_hellaswag(s) for s in r["endings"]]
                question="Which continuation best completes this context?\n"+native
            else:
                native=f"Question: {r['goal']}\nAnswer:"
                question=r["goal"];options=[r["sol1"],r["sol2"]]
            key=norm(native)
            if key in heldout or key in used:continue
            gold=int(r["label"])
            if not 0<=gold<len(options):continue
            ids=tok.encode(mc_prompt(question,options),add_special_tokens=False)
            if len(ids)>1024:continue
            used.add(key);rows.append(dict(id=f"train:{int(i)}",input_ids=ids,answer=gold,n_choices=len(options)))
            if len(rows)==a.n:break
        assert len(rows)==a.n
        data[task]=rows;del ds
    meta=manifest["revisions"]["wikitext"]
    ds=load_dataset(meta["repo"],meta["config"],split="train",revision=meta["revision"])
    tokens=tok.encode("\n\n".join(ds["text"]),add_special_tokens=False)
    # Select disjoint context/target spans in independent WikiText train text.
    starts=np.arange(0,len(tokens)-a.wiki_context,a.wiki_context+1)
    selected=np.sort(np.random.default_rng(45).choice(starts,a.n,replace=False))
    data["wikitext"]=[dict(id=f"train_token:{int(b)}",input_ids=tokens[int(b):int(b)+a.wiki_context],
                            next_token=int(tokens[int(b)+a.wiki_context])) for b in selected]
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:json.dump(dict(spec=spec,tasks=data),f,separators=(",",":"))
    tmp.replace(path)
    return data


def collect(model,rows,choice,task,a):
    model.eval()
    # No parameter gradients or optimizer. Embedding output is the only leaf requiring grad.
    handle=model.model.embed_tokens.register_forward_hook(lambda m,i,o:o.detach().requires_grad_(True))
    gradients=[]
    losses=[]
    try:
        for j,row in enumerate(rows):
            with torch.enable_grad():
                z,h=R.forward(model,row,list(range(28)),True)
                if task=="wikitext":
                    loss=F.cross_entropy(z[None,:],torch.tensor([row["next_token"]],device="cuda"))
                else:
                    c=z[choice[:row["n_choices"]]]
                    loss=F.cross_entropy(c[None,:],torch.tensor([row["answer"]],device="cuda"))
                gs=torch.autograd.grad(loss,[h[k] for k in range(28)],retain_graph=False)
                gradients.append(torch.stack([g[0,-1].detach().float().cpu() for g in gs]))
                losses.append(float(loss.detach()))
            if (j+1)%16==0 or (j+1)==len(rows):
                print(task,"calibration gradient",j+1,"/",len(rows),flush=True)
    finally:handle.remove()
    array=torch.stack(gradients).numpy()
    assert np.isfinite(array).all() and array.shape[:2]==(a.n,28)
    return array,losses


def unit_rows(x):
    x=torch.as_tensor(x,dtype=torch.float32)
    return x/x.norm(dim=1,keepdim=True).clamp_min(1e-12)


def basis(x,k):
    """Uncentered leading gradient directions from row-normalized gradients."""
    x=unit_rows(x)
    eig,u=torch.linalg.eigh(x@x.T)
    idx=torch.argsort(eig,descending=True)
    vals=eig[idx]
    retain=min(k,int((vals>max(float(vals[0])*1e-6,1e-10)).sum()))
    assert retain>0
    vectors=(u[:,idx[:retain]].T@x)/vals[:retain].sqrt()[:,None]
    # QR removes small numerical orthogonality error.
    q,_=torch.linalg.qr(vectors.T,mode="reduced")
    return q.T.numpy()


def cosine(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    d=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/d) if d>1e-30 else float("nan")


def describe(x,k):
    # The diagonal Fisher uses raw per-example squared gradients, matching recovery's estimator.
    f=np.square(x.astype(np.float64)).mean(0)
    mean=unit_rows(x).mean(0).numpy()
    b=basis(x,k)
    top=np.argsort(f)[-max(1,len(f)//10):]
    return f,mean,b,set(top.tolist())


def similarity(x,y):
    f,g=x[0],y[0]
    overlap=x[2]@y[2].T
    s=np.linalg.svd(overlap,compute_uv=False).clip(0,1)
    return dict(fisher_cosine=cosine(f,g),fisher_spearman=float(spearmanr(f,g).statistic),
                fisher_top10_jaccard=len(x[3]&y[3])/len(x[3]|y[3]),
                mean_gradient_cosine=cosine(x[1],y[1]),
                gradient_subspace_overlap=float(np.mean(s*s)),
                gradient_rank_a=x[2].shape[0],gradient_rank_b=y[2].shape[0])


def analyze(a,arrays):
    metrics=[];within=[]
    for layer in range(28):
        desc={task:describe(arrays[task][:,layer,:],a.rank) for task in TASKS}
        for t,u in itertools.combinations(TASKS,2):
            metrics.append(dict(layer=layer,task_a=t,task_b=u,
                                directly_constrained=int(layer in R.LAYERS),**similarity(desc[t],desc[u])))
        # Half-sample reliability benchmark, not an equally powered cross-task significance test.
        for j,task in enumerate(TASKS):
            perm=np.random.default_rng(100+j).permutation(a.n)
            first,second=np.array_split(perm,2)
            z=arrays[task][:,layer,:]
            within.append(dict(layer=layer,task=task,**similarity(
                describe(z[first],a.rank),describe(z[second],a.rank))))
    df=pd.DataFrame(metrics);df.to_csv(a.out/"gradient_similarity_by_layer.csv",index=False)
    pd.DataFrame(within).to_csv(a.out/"within_task_split_half.csv",index=False)
    cols=["fisher_cosine","fisher_spearman","fisher_top10_jaccard","mean_gradient_cosine","gradient_subspace_overlap"]
    df.groupby(["task_a","task_b"])[cols].mean().reset_index().to_csv(a.out/"gradient_similarity_summary.csv",index=False)
    df[df.directly_constrained==1].groupby(["task_a","task_b"])[cols].mean().reset_index().to_csv(
        a.out/"gradient_similarity_constrained_layers.csv",index=False)
    prior=[];corr=[]
    for task in TASKS[1:]:
        x=pd.read_csv(a.original/"ood/standard_ft"/f"{task}_layer_shift.csv")
        y=pd.read_csv(a.original/"ood/fisher_ft"/f"{task}_layer_shift.csv")
        assert x.layer.equals(y.layer)
        z=df[(df.task_a=="mmlu")&(df.task_b==task)].copy()
        d=pd.DataFrame(dict(layer=x.layer,nmse_standard=x.nmse,nmse_fisher=y.nmse))
        d["nmse_reduction"]=d.nmse_standard-d.nmse_fisher
        d["nmse_reduction_pct"]=100*d.nmse_reduction/d.nmse_standard
        z=z.merge(d,on="layer",validate="one_to_one");prior.append(z)
        for metric in cols:
            # Layers are dependent; these correlations are descriptive, not inferential p-values.
            corr.append(dict(task=task,metric=metric,n_layers=len(z),
                             spearman_nmse_reduction=float(spearmanr(z[metric],z.nmse_reduction).statistic),
                             spearman_relative_nmse_reduction=float(spearmanr(z[metric],z.nmse_reduction_pct).statistic)))
    pd.concat(prior,ignore_index=True).to_csv(a.out/"gradient_vs_ood_layer_shift.csv",index=False)
    pd.DataFrame(corr).to_csv(a.out/"gradient_vs_shift_correlations.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,key,title in zip(axes,["fisher_cosine","gradient_subspace_overlap"],
                             ["Diagonal Fisher cosine","Gradient subspace overlap"]):
        mat=np.eye(len(TASKS))
        for i,t in enumerate(TASKS):
            for j,u in enumerate(TASKS[i+1:],i+1):
                mat[i,j]=mat[j,i]=df[(df.task_a==t)&(df.task_b==u)][key].mean()
        im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis")
        ax.set_xticks(range(4),TASKS,rotation=30,ha="right");ax.set_yticks(range(4),TASKS)
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{mat[i,j]:.3f}",ha="center",va="center",
                                       color="white" if mat[i,j]<.55 else "black")
        ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.046)
    fig.tight_layout();fig.savefig(a.out/"gradient_similarity_heatmaps.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,task,z in zip(axes,TASKS[1:],prior):
        ax.scatter(z.fisher_cosine,z.nmse_reduction_pct,c=np.where(z.directly_constrained==1,"#d88b39","#437cba"))
        ax.set_title(task);ax.set_xlabel("MMLU vs task Fisher cosine");ax.set_ylabel("NMSE reduction (%)")
    fig.tight_layout();fig.savefig(a.out/"fisher_vs_shift.png",dpi=180);plt.close(fig)
    print("Complete:",a.out/"gradient_similarity_summary.csv",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/ood_fisher_diagnostics_run/gradients"))
    p.add_argument("--n",type=int,default=128,help="Use 128 for exact original MMLU Fisher sampling")
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--wiki-context",type=int,default=128)
    a=p.parse_args()
    a.original=a.original.resolve();a.out=a.out.resolve()
    assert a.original!=a.out and a.original not in a.out.parents
    assert 8<=a.n<=128 and 1<=a.rank<=a.n//2 and a.wiki_context>0
    archive,mask,manifest,ev=locked(a.original)
    a.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    rows=make_calibration(a,archive,manifest,tok)
    E.lock_json(a.out/"gradient_config.json",dict(
        inputs_sha256=ev["inputs_sha256"],manifest_sha256=ev["manifest_sha256"],
        calibration_sha256=E.sha_file(a.out/"calibration_manifest.json.gz"),
        n=a.n,rank=a.rank,wiki_context=a.wiki_context,torch_version=torch.__version__))
    torch.set_num_threads(min(8,torch.get_num_threads()))
    pending=[task for task in TASKS if not (a.out/f"{task}_gradients.npz").exists()]
    if pending:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        R.seed()
        m=AutoModelForCausalLM.from_pretrained(R.MODEL,revision=R.REV,torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",low_cpu_mem_usage=True).cuda().eval()
        m.config.use_cache=False
        for param in m.parameters():param.requires_grad_(False)
        ids=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
        assert all(len(v)==1 for v in ids)
        choice=torch.tensor([v[0] for v in ids],device="cuda")
        for task in pending:
            grads,losses=collect(m,rows[task],choice,task,a)
            tmp=a.out/f"{task}_gradients.tmp.npz"
            np.savez_compressed(tmp,gradients=grads,losses=losses)
            tmp.replace(a.out/f"{task}_gradients.npz")
        del m;torch.cuda.empty_cache()
    arrays={}
    for task in TASKS:
        with np.load(a.out/f"{task}_gradients.npz",allow_pickle=False) as z:
            arrays[task]=z["gradients"]
        assert arrays[task].shape[:2]==(a.n,28)
    analyze(a,arrays)


if __name__=="__main__":main()
