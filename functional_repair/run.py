"""Functional, deployment-aware repair with paired cross-token Fisher curvature.

No optimizer, same frozen Qwen and locked original pruning mask. The optional
protected-LM branch uses independently selected training text contexts, not
benchmark test data, to constrain predicted increase in actual next-token NLL
(or teacher KL in an optional ablation).
"""
import argparse
import contextlib
import gc
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from functional_geometry import (moments,factorize,signed_ridge,reduced_moments,
                                 shrink,solve_reduced,constrained,quad,to_adapter)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"directional_repair"))
import run as V1
E,R,locked,read=V1.E,V1.R,V1.locked,V1.read

CORE=["signed_ridge","first_order","separable","tokenwise","joint","joint_refined"]
PROTECTED=["joint_guarded","mixed","protected"]


def lm_rows(a, tok, manifest):
    """Independent fixed nonoverlapping WikiText train spans, held-out from test."""
    if not a.lm_calibration:return [],[]
    meta=manifest["revisions"]["wikitext"]
    ds=load_dataset(meta["repo"],meta["config"],split="train",revision=meta["revision"])
    tokens=tok.encode("\n\n".join(ds["text"]),add_special_tokens=False)
    starts=np.arange(0,len(tokens)-a.lm_context,a.lm_context+1)
    rng=np.random.default_rng(298)
    selected=rng.choice(starts,a.lm_calibration+a.lm_validation,replace=False)
    rows=[dict(id=f"wiki_train:{int(s)}",
               input_ids=tokens[int(s):int(s)+a.lm_context],
               next_ids=tokens[int(s)+1:int(s)+a.lm_context+1]) for s in selected]
    return rows[:a.lm_calibration],rows[a.lm_calibration:]


def collect(a,dense,student,rows,choice,domain):
    """Differentiate the same all-token intervention that will be deployed."""
    output=[]
    rng=torch.Generator(device="cuda");rng.manual_seed(42 if domain=="mmlu" else 43)
    ci=choice if a.objective=="choice" and domain=="mmlu" else None
    for j,row in enumerate(rows):
        pos=V1.positions(row,a) if ci is not None else np.unique(np.linspace(
            0,len(row["input_ids"])-1,min(a.positions,len(row["input_ids"])),dtype=int)).tolist()
        n=len(pos)
        nll=(domain=="lm" and a.lm_objective=="nll")
        if nll:
            t=torch.tensor([row["next_ids"][i] for i in pos],device="cuda")
            hd=None
        else:
            with torch.no_grad(),V1.capture(dense,a.layer) as d:
                t=V1.logits(dense,row,pos,ci)
                hd=d["h"][0].float()
        with torch.enable_grad(),V1.capture(student,a.layer,leaf=True) as s:
            z=V1.logits(student,row,pos,ci)
            h=s["h"]
            l=torch.nn.functional.cross_entropy(z,t) if nll else V1.kl(z,t).mean()
            g=torch.autograd.grad(l,h,retain_graph=True)[0][0].float()
            f=[]
            for k in range(a.score_draws):
                y=torch.multinomial(z.detach().softmax(-1),1,generator=rng)
                score=z.log_softmax(-1).gather(1,y).sum()/math.sqrt(n)
                sf=torch.autograd.grad(score,h,retain_graph=k+1<a.score_draws)[0][0].float()
                f.append(sf.cpu().numpy())
            hp=h[0].detach().float()
        record=dict(x=hp.cpu().numpy(),e=(hp-hd).cpu().numpy() if hd is not None else np.zeros_like(hp.cpu().numpy()),
                    g=g.cpu().numpy(),f=np.stack(f),id=row["id"],loss=float(l.detach()))
        assert all(np.isfinite(record[k]).all() for k in ("x","e","g","f"))
        output.append(record)
        if (j+1)%16==0 or j+1==len(rows):
            print("All-token functional gradients",domain,j+1,"/",len(rows),flush=True)
    return output


def augment(records,mean,scale):
    for r in records:
        x=(r["x"]-mean)/scale
        r["x"]=np.concatenate([x,np.ones((len(x),1),np.float32)],1)



@contextlib.contextmanager
def coefficient_hook(student,a,V,U,K,mean,scale):
    """Differentiate through the actual clipped, all-token deployed adapter."""
    v=torch.as_tensor(V,device="cuda",dtype=torch.float32)
    u=torch.as_tensor(U,device="cuda",dtype=torch.float32)
    mu=torch.as_tensor(mean,device="cuda",dtype=torch.float32)
    def hook(mod,ins,out):
        h=V1.hidden(out);x=h.float()
        features=((x-mu)/scale)@v[:-1]+v[-1]
        delta=(features@K)@u.T
        if a.clip>0:
            cap=a.clip*x.norm(dim=-1,keepdim=True)
            delta=delta*(cap/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
        return V1.replace(out,(x+delta).to(h.dtype))
    hand=student.model.layers[a.layer].register_forward_hook(hook)
    try:yield
    finally:hand.remove()


def refine(a,dense,student,train,choice,V,U,K,mean,scale):
    """One relinearization of the actual deployed (clipped) adapter in k^2.

    Choose anchor on calibration only from fixed [0,.125,.5,1] grid; estimate
    exact coefficient gradients and sampled Fisher at anchor; accept a trial
    update only if measured calibration KL decreases. No new adapter rank.
    """
    ci=choice if a.objective=="choice" else None
    cached=[]
    with torch.no_grad():
        for row in train:
            pos=V1.positions(row,a)
            cached.append((row,pos,V1.logits(dense,row,pos,ci).cpu()))
    def actual_loss(k):
        # This is the stored adapter's actual deployment path, incl. clipping.
        f=to_adapter(V,U,k,mean,scale)
        with torch.no_grad(), V1.repair_hook(student,a,f,1.):
            return float(np.mean([float(V1.kl(V1.logits(student,row,pos,ci),t.cuda()).mean())
                                  for row,pos,t in cached]))
    anchors=[(step,actual_loss(K*step)) for step in [0.,.125,.5,1.]]
    step0,loss0=min(anchors,key=lambda z:(z[1],z[0]))
    anchor=K*step0
    n=K.size;ell=np.zeros(n);H=np.zeros((n,n))
    coef=torch.tensor(anchor,device="cuda",dtype=torch.float32,requires_grad=True)
    rng=torch.Generator(device="cuda");rng.manual_seed(44)
    print("Relinearizing actual clipped joint adapter; calibration anchor",step0,loss0,flush=True)
    for j,(row,pos,t) in enumerate(cached):
        with torch.enable_grad(),coefficient_hook(student,a,V,U,coef,mean,scale):
            z=V1.logits(student,row,pos,ci)
            loss=V1.kl(z,t.cuda()).mean()
            ell+=torch.autograd.grad(loss,coef,retain_graph=True)[0].detach().cpu().numpy().reshape(-1)
            for draw in range(a.score_draws):
                y=torch.multinomial(z.detach().softmax(-1),1,generator=rng)
                score=z.log_softmax(-1).gather(1,y).sum()/math.sqrt(len(pos))
                q=torch.autograd.grad(score,coef,retain_graph=draw+1<a.score_draws)[0].detach().cpu().numpy().reshape(-1)
                H+=np.outer(q,q)/a.score_draws
        if (j+1)%16==0 or j+1==len(cached):
            print("Coefficient relinearization",j+1,"/",len(cached),flush=True)
    ell/=len(cached);H/=len(cached)
    dk=solve_reduced(ell,H,a.shrink).reshape(K.shape)
    # Actual nonlinear line acceptance, rather than relying on surrogate decrease.
    trials=[(0.,loss0)]+[(s,actual_loss(anchor+s*dk)) for s in [.125,.5,1.]]
    step1,loss1=min(trials,key=lambda z:(z[1],z[0]))
    result=anchor+step1*dk
    audit=dict(anchor_trials=anchors,anchor_scale=step0,anchor_calibration_kl=loss0,
               refinement_trials=trials,accepted_step=step1,final_calibration_kl=loss1,
               coefficient_fisher_rank=int(np.linalg.matrix_rank(H)),
               local_predicted_delta=quad(ell,shrink(H,a.shrink),(step1*dk).reshape(-1)))
    return to_adapter(V,U,result,mean,scale),audit


def fit(a,dense,student,train,lm,choice):
    path=a.out/"fit.npz"
    if path.exists():
        with np.load(path) as data:
            return {name:{k:data[f"{name}_{k}"] for k in ("w","mean","bias","u")}
                    for name in V1.BASES}
    rows=collect(a,dense,student,train,choice,"mmlu")
    n=sum(len(r["x"]) for r in rows)
    # Global scale keeps homogeneous bias well-conditioned. Fit only MMLU train.
    mean=(sum(r["x"].sum(0,dtype=np.float64) for r in rows)/n).astype(np.float32)
    scale=max(float(np.sqrt(sum(np.sum((r["x"]-mean)**2,dtype=np.float64)
                                for r in rows)/(n*len(mean)))),1e-6)
    augment(rows,mean,scale)
    print("Building functional moments",flush=True)
    C,B,F,M,S=moments(rows)
    sv,su,sk,sa=signed_ridge(C,M,S,a.rank,a.damp_x)
    av,au,ak,aa=factorize(C,B,F,a.rank,a.damp_x,a.damp_f,False)
    v,u,k,ta=factorize(C,B,F,a.rank,a.damp_x,a.damp_f,True)
    ell,Hj,Ht=reduced_moments(rows,v,u)
    qj=solve_reduced(ell,Hj,a.shrink)
    qt=solve_reduced(ell,Ht,a.shrink)
    k0=k.reshape(-1)
    fits={"signed_ridge":to_adapter(sv,su,sk,mean,scale),
          "first_order":to_adapter(av,au,ak,mean,scale),
          "separable":to_adapter(v,u,k,mean,scale),
          "tokenwise":to_adapter(v,u,qt.reshape(k.shape),mean,scale),
          "joint":to_adapter(v,u,qj.reshape(k.shape),mean,scale)}
    A=shrink(Hj,a.shrink)
    audit=dict(layer=a.layer,rank=a.rank,calibration_prompts=len(rows),all_token_rows=n,
               score_draws=a.score_draws,mean_initial_kl=float(np.mean([r["loss"] for r in rows])),
               whitening_scale=scale,signed=sa,first_order=aa,separable=ta,
               joint_token_curvature_relative_difference=float(np.linalg.norm(Hj-Ht)/max(np.linalg.norm(Hj),1e-12)),
               reduced_dimension=len(ell),joint_rank=int(np.linalg.matrix_rank(Hj)),
               predicted_mmlu_quadratic={name:quad(ell,A,q) for name,q in
                                         [("separable",k0),("tokenwise",qt),("joint",qj)]})
    fits["joint_refined"],audit["relinearization"]=refine(a,dense,student,train,choice,
                                                              v,u,qj.reshape(k.shape),mean,scale)
    if lm:
        lmdata=collect(a,dense,student,lm,choice,"lm")
        augment(lmdata,mean,scale)
        lp,Hp,Hpt=reduced_moments(lmdata,v,u)
        D=shrink(Hp,a.shrink)
        # Same MMLU-selected V,U and same LM calibration/validation:
        # fixed-weight multiobjective vs a quadratic no-increase constraint.
        qm=-np.linalg.solve(A+a.mix_weight*D,ell+a.mix_weight*lp)
        qp,dual,value=constrained(ell,Hj,lp,Hp,a.shrink)
        fits.update(joint_guarded=fits["joint"],
                    mixed=to_adapter(v,u,qm.reshape(k.shape),mean,scale),
                    protected=to_adapter(v,u,qp.reshape(k.shape),mean,scale))
        audit["protection"]={"lm_prompts":len(lmdata),
                            "lm_objective":a.lm_objective,
                            "lm_initial_loss":float(np.mean([r["loss"] for r in lmdata])),
                            "dual_multiplier":float(dual) if np.isfinite(dual) else None,
                            "constraint_surrogate_value":value,
                            "predicted_loss_changes":{name:dict(mmlu=quad(ell,A,q),lm=quad(lp,D,q)) 
                                                   for name,q in [("joint",qj),("mixed",qm),("protected",qp)]}}
        del lmdata
    # Important: no model-wide or actual nonlinear guarantee follows from the local QP.
    E.write_json(a.out/"fit_audit.json",audit)
    tmp=a.out/"fit.tmp.npz"
    np.savez_compressed(tmp,**{f"{n}_{k}":v for n,item in fits.items() for k,v in item.items()})
    tmp.replace(path)
    del rows,C,B,F,M,S;gc.collect()
    return fits


@torch.no_grad()
def choose_scales(a,dense,student,val,lmval,fits,choice):
    path=a.out/"scales.json"
    if path.exists():return read(path)
    def prepare(rows,domain):
        ci=choice if a.objective=="choice" and domain=="mmlu" else None
        cached=[]
        for row in rows:
            pos=V1.positions(row,a) if ci is not None else np.unique(np.linspace(
                0,len(row["input_ids"])-1,min(a.positions,len(row["input_ids"])),dtype=int)).tolist()
            nll=(domain=="lm" and a.lm_objective=="nll")
            target=torch.tensor([row["next_ids"][i] for i in pos]) if nll else V1.logits(dense,row,pos,ci).cpu()
            cached.append((row,pos,ci,target,nll))
        return cached
    mc=prepare(val,"mmlu");lc=prepare(lmval,"lm")
    def evaluate(cache,name,scale):
        total=0.
        if not cache:return None
        with V1.repair_hook(student,a,fits[name],scale):
            for row,pos,ci,t,nll in cache:
                z=V1.logits(student,row,pos,ci)
                total+=float(torch.nn.functional.cross_entropy(z,t.cuda()) if nll else V1.kl(z,t.cuda()).mean())
        return total/len(cache)
    base_m=evaluate(mc,"joint",0)
    base_l=evaluate(lc,"joint",0)
    results=[];selected={};joint_scores=None
    for name in V1.BASES:
        # joint_guarded is same map as joint, with selection-only protection.
        if name=="joint_guarded":
            assert joint_scores is not None
            scores=joint_scores
        else:
            scores=[]
            for s in a.scales:
                m=base_m if s==0 else evaluate(mc,name,s)
                l=base_l if s==0 else evaluate(lc,name,s)
                scores.append((s,m,l))
            if name=="joint":joint_scores=scores
        guard=(name in PROTECTED)
        feasible=[item for item in scores if not guard or item[2]<=base_l+a.guard_tol]
        assert feasible, "Scale zero should satisfy no-harm validation constraint"
        best=min(feasible,key=lambda q:(q[1],q[0]))
        selected[name]=best[0]
        for s,m,l in scores:
            results.append(dict(arm=name,scale=s,mmlu_kl=m,lm_loss=l,
                                guard_applied=guard,feasible=(not guard or l<=base_l+a.guard_tol),
                                selected=s==best[0]))
        print("Validation",name,best,"LM baseline",base_l,flush=True)
    pd.DataFrame(results).to_csv(a.out/"validation_scales.csv",index=False)
    E.write_json(path,selected)
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/functional_repair_run"))
    p.add_argument("--layer",type=int,default=20)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--calibration",type=int,default=128)
    p.add_argument("--validation",type=int,default=64)
    p.add_argument("--positions",type=int,default=4)
    p.add_argument("--score-draws",type=int,default=2)
    p.add_argument("--objective",choices=["vocab","choice"],default="vocab")
    p.add_argument("--damp-x",type=float,default=.01)
    p.add_argument("--damp-f",type=float,default=.1)
    p.add_argument("--shrink",type=float,default=.25)
    p.add_argument("--clip",type=float,default=.25)
    p.add_argument("--scales",nargs="+",type=float,default=[0.,.0625,.125,.25,.5,1.,1.5])
    p.add_argument("--lm-calibration",type=int,default=0)
    p.add_argument("--lm-objective",choices=["nll","kl"],default="nll")
    p.add_argument("--lm-validation",type=int,default=32)
    p.add_argument("--lm-context",type=int,default=128)
    p.add_argument("--guard-tol",type=float,default=.0)
    p.add_argument("--mix-weight",type=float,default=1.)
    p.add_argument("--fit-only",action="store_true",help="calibration and validation; no test")
    p.add_argument("--ood",action="store_true",help="full original OOD evaluation")
    a=p.parse_args()
    assert 0<=a.layer<28 and 1<=a.rank<=64 and 1<=a.calibration<=1024
    assert 1<=a.validation<=128 and a.positions>0 and a.score_draws>=1
    assert a.damp_x>0 and a.damp_f>0 and 0<a.shrink<=1 and a.clip>=0
    assert 0. in a.scales and all(s>=0 for s in a.scales) and len(set(a.scales))==len(a.scales)
    assert a.lm_calibration>=0 and a.lm_validation>0 and a.lm_context>1
    assert a.guard_tol>=0 and a.mix_weight>0
    a.original=a.original.resolve();a.out=a.out.resolve()
    assert a.out!=a.original and a.original not in a.out.parents
    archive,mask,manifest,ev=locked(a.original)
    for key in ("batch_size","logit_chunk","context","stride"):
        setattr(a,key,ev[key])
    V1.BASES=CORE+(PROTECTED if a.lm_calibration else [])
    a.out.mkdir(parents=True,exist_ok=True)
    a.scales=sorted(a.scales)
    spec={k:v for k,v in vars(a).items() if k not in ("out","original","fit_only","ood")}
    spec.update(model_revision=R.REV,torch_version=torch.__version__,
                inputs_sha256=ev["inputs_sha256"],mask_sha256=ev["mask_sha256"],
                manifest_sha256=ev["manifest_sha256"],arms=V1.BASES,
                original_eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"))
    E.lock_json(a.out/"config.json",spec)
    if not a.fit_only:E.lock_json(a.out/"repair_eval_config.json",dict(ood=a.ood))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(min(torch.get_num_threads(),8));R.seed()
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    ci=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
    assert all(len(i)==1 for i in ci)
    choice=torch.tensor([i[0] for i in ci],device="cuda")
    train=V1.restore(tok,archive,"auxiliary_train",a.calibration)
    val=V1.restore(tok,archive,"validation",a.validation)
    assert not ({x["normalized_question"] for x in train}&{x["normalized_question"] for x in val})
    lm,lmval=lm_rows(a,tok,manifest)
    E.lock_json(a.out/"calibration_rows.json",dict(train=train,validation=val,lm_train=lm,lm_validation=lmval))
    dense=V1.load_student();student=V1.load_student(mask)
    fits=fit(a,dense,student,train,lm,choice)
    scales=choose_scales(a,dense,student,val,lmval,fits,choice)
    if not a.fit_only:
        V1.repair_eval(a,dense,student,tok,archive,manifest,fits,scales,choice)
    print("Complete:",a.out,flush=True)
if __name__=="__main__":main()
