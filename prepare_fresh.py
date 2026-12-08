"""Fresh controlled experiment, NOT a reconstruction of archived masks."""
import argparse, gzip, json, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from run_recovery import MODEL, REV, DATA_REV, seed, forward

SUBJECTS={"elementary_mathematics":"math","high_school_mathematics":"math",
"clinical_knowledge":"medical","professional_medicine":"medical",
"high_school_us_history":"humanities","high_school_geography":"humanities"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="/workspace/fresh_inputs.json.gz")
    p.add_argument("--calib",type=int,default=32)
    args=p.parse_args()
    path=Path(args.out)
    if path.exists():
        with gzip.open(path,"rt") as f: old=json.load(f)
        assert old.get("input_mode")=="fresh_rank_fusion_v1"
        print("Using existing fresh bundle",path,flush=True); return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert args.calib>=4
    seed()
    rng=np.random.default_rng(42)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    def norm(q):return " ".join(q.lower().split())
    def encode(r):
        prompt="The following is a multiple-choice question. Choose the correct answer.\n\n"+r["question"]+"\n"+"\n".join(f"{c}. {v}" for c,v in zip("ABCD",r["choices"]))+"\nAnswer:"
        return tok.encode(prompt,add_special_tokens=False)
    test=[]; used=set()
    ds=load_dataset("cais/mmlu","all",split="test",revision=DATA_REV)
    for subject,domain in SUBJECTS.items():
        pool=[i for i,s in enumerate(ds["subject"]) if s==subject]
        selected=0
        for i in rng.permutation(pool):
            r=ds[int(i)];t=encode(r);q=norm(r["question"])
            if q in used or len(t)>1024:continue
            used.add(q); test.append(dict(id=f"{subject}:{int(i)}",subject=subject,domain=domain,answer=int(r["answer"]),input_ids=t,question=r["question"]))
            selected+=1
            if selected==100:break
        assert selected==100,subject
    del ds
    def sample(split,n):
        ds=load_dataset("cais/mmlu","all",split=split,revision=DATA_REV)
        manifest=[]; rows=[]
        for i in rng.permutation(len(ds)):
            r=ds[int(i)];q=norm(r["question"])
            if q in used:continue
            t=encode(r)
            if len(t)>384:continue
            used.add(q)
            manifest.append(dict(source_index=int(i),answer=int(r["answer"]),n_tokens=len(t)))
            rows.append(dict(input_ids=t,answer=int(r["answer"])))
            if len(rows)==n:break
        assert len(rows)==n,split
        return manifest,rows
    tm,tr=sample("auxiliary_train",1024)
    vm,vr=sample("validation",128)
    print("Dataset ready. Computing fresh calibration scores.",flush=True)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    m.config.use_cache=False
    for w in m.parameters():w.requires_grad_(False)
    choice_ids=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
    assert all(len(x)==1 for x in choice_ids)
    choice=torch.tensor([x[0] for x in choice_ids],device="cuda")
    layers=m.model.layers
    width=layers[0].mlp.down_proj.in_features
    assert len(layers)==28 and width==8960
    energy=torch.zeros((len(layers),width),device="cuda")
    taylor=torch.zeros_like(energy)
    fisher=torch.zeros_like(energy)
    projected=torch.zeros_like(energy)
    current={}
    handles=[]
    # Fit output-direction proxy once per layer: leading singular directions of
    # down projection. This is a weight-space proxy, NOT historical PCA.
    for k,l in enumerate(layers):
        w=l.mlp.down_proj.weight.detach().float()
        energy[k]=w.square().sum(0)
        cov=w@w.T
        _,u=torch.linalg.eigh(cov)
        projected[k]=(u[:,-32:].T@w).square().sum(0)
        del w,cov,u
        def hook(mod,ins,key=k):current[key]=ins[0]
        handles.append(l.mlp.down_proj.register_forward_pre_hook(hook))
    emb=m.model.embed_tokens.register_forward_hook(lambda mod,ins,out:out.detach().requires_grad_(True))
    act=torch.zeros_like(energy)
    try:
        for j,r in enumerate(tr[:args.calib]):
            z,_=forward(m,r)
            loss=F.cross_entropy(z[choice][None,:],torch.tensor([r["answer"]],device="cuda"))
            xs=[current[k] for k in range(len(layers))]
            gs=torch.autograd.grad(loss,xs)
            for k,(x,g) in enumerate(zip(xs,gs)):
                x=x.detach().float();g=g.detach().float()
                act[k]+=x.square().mean((0,1))
                taylor[k]+=(x*g).sum((0,1)).abs()
                fisher[k]+=(x*g).square().sum((0,1))
            current.clear()
            if (j+1)%8==0:print("calibration",j+1,args.calib,flush=True)
    finally:
        emb.remove()
        for h in handles:h.remove()
    def rank(x):return x.argsort(dim=-1).argsort(dim=-1).float()/(width-1)
    t=rank(taylor); e=rank(act*energy); s=rank(act*projected); f=rank(fisher)
    scores={"gate_taylor":t,"sap_mse":t+e,"sap_pca":t+s,"sap_fisher":t+f}
    masks={}
    hashes=set()
    for name,score in scores.items():
        keep=score.topk(7168,dim=-1).indices.sort(dim=-1).values.cpu().tolist()
        fingerprint=str(keep)
        if fingerprint in hashes:raise RuntimeError("Duplicate mask: "+name)
        hashes.add(fingerprint);masks[name]=keep
    # Names are compatibility labels only; actual fresh methods are documented.
    archive=dict(input_mode="fresh_rank_fusion_v1",mc=dict(train=tm,validation=vm),test=test,masks=masks,
                 method_notes={"gate_taylor":"MC activation Taylor","sap_mse":"Taylor rank + channel output energy rank",
                 "sap_pca":"Taylor rank + weight-space projected energy rank (not historical PCA)",
                 "sap_fisher":"Taylor rank + squared MC gradient contribution rank"},calibration_count=args.calib)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:json.dump(archive,f,separators=(",",":"))
    tmp.replace(path)
    print("Saved",path,"with",len(masks),"fresh masks",flush=True)

if __name__=="__main__":main()
