"""Cross-task centered hidden-state PCA and gradient-subspace overlap.

Run AFTER focused.py, reusing dense_refs.pt. No pruning, training or repeated
full benchmark evaluation. Qwen 1.5B historical rank-16 gradient results are
reused, Qwen3 gradients are measured on independently sampled training data.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

TASKS = ["mmlu","hellaswag","piqa","wikitext"]
LABELS = ["MMLU","HellaSwag","PIQA","WikiText-2"]
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORICAL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
GRAD_COLUMNS=["fisher_cosine","fisher_spearman","fisher_top10_jaccard",
              "mean_gradient_cosine","gradient_subspace_overlap"]

def centered_basis(x, maxrank):
    """Feature-space leading PCA directions using small sample Gram eigenproblem."""
    x=np.asarray(x,dtype=np.float64)
    assert x.ndim==2 and np.isfinite(x).all()
    x=x-x.mean(axis=0,keepdims=True)
    eig,u=np.linalg.eigh(x@x.T)
    idx=np.argsort(eig)[::-1]
    eig=eig[idx];u=u[:,idx]
    good=int(np.sum(eig>max(float(eig[0])*1e-10,1e-12)))
    k=min(maxrank,good)
    if k<maxrank: raise ValueError(f"Rank deficient PCA: effective={k}, requested={maxrank}")
    v=(u[:,:k].T@x)/np.sqrt(eig[:k,None])
    q,_=np.linalg.qr(v.T,mode="reduced")
    return q.T, np.maximum(eig,0)

def overlap(a,b):
    assert a.shape==b.shape
    s=np.linalg.svd(a@b.T,compute_uv=False).clip(0,1)
    return float(np.mean(s*s))

def pca_geometry(refs, layers, anchors, n, ranks, out):
    # Independent samples need no row-to-row alignment: compare feature-space bases.
    indices={}
    for t in TASKS:
        z=refs[t]["hidden"][0]
        assert len(z)>=n
        indices[t]=np.sort(np.random.default_rng(42).choice(len(z),n,replace=False))
    (out/"pca_probe_indices.json").write_text(json.dumps({t:v.tolist() for t,v in indices.items()},indent=2))
    metrics=[];within=[];variance=[]
    for layer in range(layers):
        full={}; halves={}; eigs={}
        for j,t in enumerate(TASKS):
            x=refs[t]["hidden"][layer][indices[t]].float().numpy()
            full[t],eigs[t]=centered_basis(x,max(ranks))
            perm=np.random.default_rng(100+j).permutation(n)
            k=min(max(ranks),n//2-1)
            half1,half2=np.array_split(perm,2)
            halves[t]=(centered_basis(x[half1],k)[0],centered_basis(x[half2],k)[0])
            for rank in ranks:
                e=eigs[t]
                variance.append(dict(layer=layer,task=t,rank=rank,explained_variance_fraction=float(e[:rank].sum()/e.sum())))
        D=full[TASKS[0]].shape[1]
        for rank in ranks:
            for t,u in itertools.combinations(TASKS,2):
                metrics.append(dict(layer=layer,task_a=t,task_b=u,rank=rank,hidden_dim=D,
                    directly_constrained=int(layer in anchors),pca_subspace_overlap=overlap(full[t][:rank],full[u][:rank]),
                    isotropic_random_overlap=rank/D,n_per_task=n))
            for t in TASKS:
                if rank<=halves[t][0].shape[0]:
                    within.append(dict(layer=layer,task=t,rank=rank,
                        split_half_overlap=overlap(halves[t][0][:rank],halves[t][1][:rank]),n_per_half=n//2))
        print("Hidden PCA layer",layer,flush=True)
    df=pd.DataFrame(metrics)
    df.to_csv(out/"pca_overlap_by_layer.csv",index=False)
    pd.DataFrame(within).to_csv(out/"pca_within_task_split_half.csv",index=False)
    pd.DataFrame(variance).to_csv(out/"pca_explained_variance.csv",index=False)
    cols=["pca_subspace_overlap","isotropic_random_overlap"]
    df.groupby(["task_a","task_b","rank"])[cols].mean().reset_index().to_csv(out/"pca_overlap_summary.csv",index=False)
    df[df.directly_constrained==1].groupby(["task_a","task_b","rank"])[cols].mean().reset_index().to_csv(out/"pca_overlap_constrained_layers.csv",index=False)
    return df

def gradient_rows(cfg, run_dir, out, tok):
    # Rebuild old sample IDs with exactly the original train-only calibration
    # protocol and old tokenizer, then retokenize on Qwen3.
    import run as F
    from transformers import AutoTokenizer
    sys.path.insert(0,str(ROOT/"ood_fisher_diagnostics"))
    import gradient_similarity as GS
    from types import SimpleNamespace
    oldtok=AutoTokenizer.from_pretrained(F.MODELS["qwen15"],revision=HISTORICAL_REVISION)
    manifest=F.read_gz(run_dir/"ood_manifest.json.gz")
    from data import OOD_REVS
    meta={t:dict(repo=v[0],revision=v[1]) for t,v in OOD_REVS.items()}
    meta["wikitext"]["config"]="wikitext-2-raw-v1"
    a=SimpleNamespace(out=out,n=128,wiki_context=128)
    original=GS.make_calibration(a,F.fresh_archive(F.ROOT),dict(revisions=meta,choices=manifest["choices"]),oldtok)
    rows={}
    for t in TASKS:
        rows[t]=[]
        for row in original[t]:
            old_ids=row["input_ids"]
            prompt=oldtok.decode(old_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            ids=tok.encode(prompt,add_special_tokens=False)
            if t!="wikitext":
                # Score the exact same lettered options, validating native tokenizer boundary.
                choice=[]
                for c in "ABCD"[:row["n_choices"]]:
                    full=tok.encode(prompt+" "+c,add_special_tokens=False)
                    assert full[:-1]==ids and len(full)==len(ids)+1, "Nonuniform native answer boundary"
                    choice.append(full[-1])
                assert len(set(choice))==len(choice)
                rows[t].append(dict(id=row["id"],input_ids=ids,answer=row["answer"],choice_ids=choice))
            else:
                # Retokenize the whole original context + next token together.
                # At nonmatching native token boundaries, use the last complete
                # native prefix and its next token, and record the boundary trim.
                text=oldtok.decode(old_ids+[row["next_token"]],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                full=tok.encode(text,add_special_tokens=False)
                k=0
                while k<min(len(ids),len(full)-1) and ids[k]==full[k]:k+=1
                assert k>0
                rows[t].append(dict(id=row["id"],input_ids=full[:k],next_token=full[k],boundary_trim=len(ids)-k))
    F.E.lock_json(out/"gradient_retokenization_config.json",dict(model=cfg["model"],revision=cfg["revision"],
        old_model_revision=HISTORICAL_REVISION,n=128,rank=16,
        note="Original train calibration semantic samples; WikiText uses native next-token boundary; trims recorded"))
    F.write_gz(out/"gradient_native_calibration.json.gz",rows)
    return rows,GS

def new_gradients(cfg, run_dir, out):
    import torch
    import torch.nn.functional as NN
    from transformers import AutoTokenizer
    from types import SimpleNamespace
    import run as F
    tok=AutoTokenizer.from_pretrained(cfg["model"],revision=cfg["revision"])
    rows,GS=gradient_rows(cfg,run_dir,out,tok)
    a=SimpleNamespace(model_id=cfg["model"],revision=cfg["revision"])
    anchors=cfg["anchor_layers"];layers=int(cfg["layers"])
    pending=[t for t in TASKS if not (out/f"{t}_gradients.npz").exists()]
    if pending:
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        F.seed(42)
        m=F.model(a)
        for p in m.parameters():p.requires_grad_(False)
        handle=m.model.embed_tokens.register_forward_hook(lambda mod,ins,x:x.detach().requires_grad_(True))
        try:
            for t in pending:
                gradients=[]
                for i,r in enumerate(rows[t]):
                    with torch.enable_grad():
                        z,h=F.R.forward(m,r,range(layers),True)
                        if t=="wikitext":
                            loss=NN.cross_entropy(z[None,:],torch.tensor([r["next_token"]],device="cuda"))
                        else:
                            loss=NN.cross_entropy(z[r["choice_ids"]][None,:],torch.tensor([r["answer"]],device="cuda"))
                        gs=torch.autograd.grad(loss,[h[k] for k in range(layers)])
                        gradients.append(torch.stack([g[0,-1].detach().float().cpu() for g in gs]))
                    if (i+1)%16==0:print(t,"gradient",i+1,128,flush=True)
                path=out/f"{t}_gradients.npz"
                tmp=out/f"{t}_gradients.tmp.npz"
                x=torch.stack(gradients).numpy();assert np.isfinite(x).all()
                np.savez_compressed(tmp,gradients=x);tmp.replace(path)
        finally:handle.remove()
        del m;F.clear()
    arrays={}
    for t in TASKS:
        with np.load(out/f"{t}_gradients.npz",allow_pickle=False) as z:arrays[t]=z["gradients"]
        assert arrays[t].shape[:2]==(128,layers)
    pairs=[];within=[]
    for layer in range(layers):
        desc={t:GS.describe(arrays[t][:,layer,:],16) for t in TASKS}
        for t,u in itertools.combinations(TASKS,2):
            pairs.append(dict(layer=layer,task_a=t,task_b=u,directly_constrained=int(layer in anchors),**GS.similarity(desc[t],desc[u])))
        for j,t in enumerate(TASKS):
            i1,i2=np.array_split(np.random.default_rng(100+j).permutation(128),2)
            z=arrays[t][:,layer,:]
            within.append(dict(layer=layer,task=t,**GS.similarity(GS.describe(z[i1],16),GS.describe(z[i2],16))))
    df=pd.DataFrame(pairs)
    df.to_csv(out/"gradient_similarity_by_layer.csv",index=False)
    pd.DataFrame(within).to_csv(out/"gradient_within_task_split_half.csv",index=False)
    print("Gradient diagnostics complete",flush=True)
    return df

def gradient_geometry(cfg, run_dir, out):
    if cfg["model"]=="Qwen/Qwen2.5-1.5B":
        assert cfg["revision"]==HISTORICAL_REVISION
        hist=HERE/"historical_qwen15_gradients.csv"
        d=pd.read_csv(hist)
        df=d[d.comparison_type=="between_tasks"].drop(columns=["comparison_type","task"],errors="ignore")
        within=d[d.comparison_type=="within_task"].drop(columns=["comparison_type","task_a","task_b","directly_constrained"],errors="ignore")
        df.to_csv(out/"gradient_similarity_by_layer.csv",index=False)
        within.to_csv(out/"gradient_within_task_split_half.csv",index=False)
        print("Reused historical Qwen 1.5B gradient diagnostics",flush=True)
    else:
        df=new_gradients(cfg,run_dir,out)
    df.groupby(["task_a","task_b"])[GRAD_COLUMNS].mean().reset_index().to_csv(out/"gradient_similarity_summary.csv",index=False)
    df[df.directly_constrained==1].groupby(["task_a","task_b"])[GRAD_COLUMNS].mean().reset_index().to_csv(out/"gradient_similarity_constrained_layers.csv",index=False)
    return df

def plot(pca,grad,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pca=pca[pca["rank"]==16]
    specs=[(pca,"pca_subspace_overlap","Centered hidden PCA (k=16)")]
    if grad is not None:
        specs.extend([(grad,"gradient_subspace_overlap","Gradient subspace (k=16)"),(grad,"fisher_cosine","Diagonal Fisher cosine")])
    fig,axs=plt.subplots(1,len(specs),figsize=(4.9*len(specs),4.6),squeeze=False)
    for ax,(df,col,title) in zip(axs[0],specs):
        mat=np.eye(4)
        for i,t in enumerate(TASKS):
            for j,u in enumerate(TASKS[i+1:],i+1):
                mat[i,j]=mat[j,i]=df[(df.task_a==t)&(df.task_b==u)][col].mean()
        im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis")
        ax.set_xticks(range(4),LABELS,rotation=25,ha="right");ax.set_yticks(range(4),LABELS)
        for i in range(4):
            for j in range(4):ax.text(j,i,f"{mat[i,j]:.3f}",ha="center",va="center",color="white" if mat[i,j]<.55 else "black")
        ax.set_title(title);fig.colorbar(im,ax=ax,fraction=.046)
    fig.suptitle("Cross-task geometry | mean across transformer layers")
    fig.tight_layout();fig.savefig(out/"task_overlap_heatmaps.png",dpi=220);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--pca-only",action="store_true",help="Only analyze hidden-state cache; CPU-only")
    a=p.parse_args();run_dir=a.run_dir.resolve();out=(a.out or run_dir/"task_overlap").resolve()
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((run_dir/"config.json").read_text())
    assert cfg["model"] in ("Qwen/Qwen2.5-1.5B","Qwen/Qwen3-8B-Base")
    import torch
    torch.set_num_threads(min(torch.get_num_threads(),8))
    refs=torch.load(run_dir/"dense_refs.pt",map_location="cpu",weights_only=False)
    assert set(TASKS).issubset(refs)
    pca=pca_geometry(refs,int(cfg["layers"]),cfg["anchor_layers"],256,[8,16,32],out)
    del refs
    grad=None if a.pca_only else gradient_geometry(cfg,run_dir,out)
    (out/"overlap_protocol.json").write_text(json.dumps(dict(model=cfg["model"],revision=cfg["revision"],
        pca_n=256,pca_ranks=[8,16,32],pca="centered residual-stream hidden states at final probe token; equal-size held-out probes; descriptive",
        gradient_n=128,gradient_rank=16,gradient="uncentered row-normalized gradients from train calibration; diagonal Fisher from raw squared gradients",
        gradient_source=("historical_qwen15" if cfg["model"]=="Qwen/Qwen2.5-1.5B" else "new_qwen8") if grad is not None else "not_run",
        note="Representation and gradient diagnostics use different input protocols; overlap is descriptive, not causal. Same-layer only, no cross-model coordinate alignment."),indent=2))
    plot(pca,grad,out)
    print("Complete task overlap:",out,flush=True)
if __name__=="__main__":main()
