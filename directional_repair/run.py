"""Matched-shift causal diagnostic and signed, low-rank, teacher-free repair.

Only the original locked mask, MMLU train/validation rows, and evaluation
manifest are used. Oracle diagnostic needs dense test states (not deployment).
The learned repair uses only student activations at inference.
"""
import argparse
import contextlib
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from geometry import make_bases, fit_ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ood_fisher_diagnostics"))
from common import E, R, locked, read

BASES = ["signed", "error_pca", "gradient_pca", "fisher_pca", "random"]
ALL_BASES = BASES + ["adverse"]


def restore(tok, archive, split, limit):
    key = "train" if split == "auxiliary_train" else "validation"
    ds = load_dataset("cais/mmlu", "all", split=split, revision=R.DATA_REV)
    testq = {" ".join(r["question"].lower().split()) for r in archive["test"]}
    rows = []
    for item in archive["mc"][key][:limit]:
        r = ds[int(item["source_index"])]
        shift = (int(item["answer"]) - int(r["answer"])) % 4
        if key != "train":
            assert shift == 0
        opts = list(r["choices"])
        if shift:
            opts = opts[-shift:] + opts[:-shift]
        prompt = ("The following is a multiple-choice question. Choose the correct answer.\n\n"
                  + r["question"] + "\n"
                  + "\n".join(f"{c}. {v}" for c, v in zip("ABCD", opts)) + "\nAnswer:")
        ids = tok.encode(prompt, add_special_tokens=False)
        q = " ".join(r["question"].lower().split())
        assert len(ids) == item["n_tokens"] and len(ids) <= 1024 and q not in testq
        rows.append(dict(id=f"{split}:{item['source_index']}", input_ids=ids,
                         answer=int(item["answer"]), normalized_question=q))
    assert len(rows) == limit
    return rows


def load_student(mask=None):
    # Do not create model parameters in inference_mode: need hidden gradients.
    R.seed()
    m = AutoModelForCausalLM.from_pretrained(
        R.MODEL, revision=R.REV, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    m.config.use_cache = False
    if mask is not None:
        m = R.prune(m, mask)
    m = m.cuda().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


def replace(out, value):
    return (value, *out[1:]) if isinstance(out, tuple) else value


@contextlib.contextmanager
def capture(model, layer, leaf=False):
    box = {}
    def hook(mod, ins, out):
        h = hidden(out)
        if leaf:
            h = h.detach().requires_grad_(True)
        box["h"] = h
        return replace(out, h) if leaf else None
    hand = E.core(model).model.layers[layer].register_forward_hook(hook)
    try:
        yield box
    finally:
        hand.remove()


def positions(row, a):
    length = len(row["input_ids"])
    if a.objective == "choice":
        return [-1]
    return np.unique(np.linspace(0, length-1, min(a.positions, length), dtype=int)).tolist()


def logits(model, row, pos, choice=None):
    net = E.core(model)
    ids = torch.tensor(row["input_ids"], device="cuda")[None, :]
    s = net.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    z = net.lm_head(s[0, pos]).float()
    return z if choice is None else z[:, choice]


def kl(z, teacher):
    return F.kl_div(F.log_softmax(z, -1), F.softmax(teacher, -1),
                    reduction="none").sum(-1)


def calibrate(a, dense, student, rows, choice):
    err, grad, x, fisher = [], [], [], []
    rng=torch.Generator(device="cuda");rng.manual_seed(42)
    choice_ids = choice if a.objective == "choice" else None
    for i, row in enumerate(rows):
        pos = positions(row, a)
        # no_grad, not inference_mode, so teacher logits may enter autograd loss.
        with torch.no_grad(), capture(dense, a.layer) as d:
            t = logits(dense, row, pos, choice_ids)
            hd = d["h"][0, pos].float()
        with torch.enable_grad(), capture(student, a.layer, leaf=True) as p:
            z = logits(student, row, pos, choice_ids)
            loss = kl(z, t).sum()
            g = torch.autograd.grad(loss, p["h"], retain_graph=True)[0][0, pos].float()
            # Independent model-distribution score samples; expected squared
            # score is Fisher (per selected token, including suffix interactions).
            y = torch.multinomial(z.detach().softmax(-1),1,generator=rng)
            score = z.log_softmax(-1).gather(1,y).sum()
            f = torch.autograd.grad(score,p["h"])[0][0,pos].float()
            hp = p["h"][0, pos].detach().float()
        x.append(hp.cpu().numpy())
        err.append((hp-hd).cpu().numpy())
        grad.append(g.cpu().numpy())
        fisher.append(f.cpu().numpy())
        if (i+1) % 16 == 0 or i+1 == len(rows):
            print("Calibration", i+1, "/", len(rows), flush=True)
    return np.concatenate(x), np.concatenate(err), np.concatenate(grad), np.concatenate(fisher)


def prepare_fit(a, dense, student, train, choice):
    f = a.out / "fit.npz"
    if f.exists():
        with np.load(f) as data:
            return {name: {k:data[f"{name}_{k}"] for k in ("w","mean","bias","u")}
                    for name in ALL_BASES}
    x, e, g, fisher = calibrate(a, dense, student, train, choice)
    bases, audit = make_bases(e, g, a.rank, fisher=fisher)
    fits = {name: fit_ridge(x, e, u, a.ridge) for name, u in bases.items()}
    audit.update(n_rows=len(x), rank=a.rank, layer=a.layer,
                 calibration_error_rms=float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
                 calibration_gradient_rms=float(np.sqrt(np.mean(np.sum(g**2, axis=1)))))
    for name, item in fits.items():
        audit[name]["ridge"] = float(item["ridge"])
        y = ((x-item["mean"])@item["w"]+item["bias"])@item["u"].T
        audit[name]["fit_correction_rms"] = float(np.sqrt(np.mean(np.sum(y*y,axis=1))))
    E.write_json(a.out/"fit_audit.json", audit)
    tmp = a.out / "fit.tmp.npz"
    np.savez_compressed(tmp, **{f"{n}_{k}":v for n,fitted in fits.items()
                               for k,v in fitted.items() if k!="ridge"})
    tmp.replace(f)
    return fits


@contextlib.contextmanager
def repair_hook(model, a, fitted, scale):
    if scale == 0:
        yield
        return
    w, mean, bias, u = [torch.as_tensor(fitted[k], device="cuda", dtype=torch.float32)
                        for k in ("w","mean","bias","u")]
    # Two low-rank matrix products + bias, no teacher or label at inference.
    def hook(mod, ins, out):
        h = hidden(out)
        x = h.float()
        delta = (((x - mean) @ w + bias) @ u.T) * scale
        if a.clip > 0:
            cap = a.clip * x.norm(dim=-1, keepdim=True)
            delta = delta * (cap / delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
        return replace(out, (x+delta).to(h.dtype))
    handle = E.core(model).model.layers[a.layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def tune(a, dense, student, val, fits, choice):
    path = a.out/"scales.json"
    if path.exists():
        return read(path)
    ci = choice if a.objective=="choice" else None
    cached = []
    for row in val:
        pos = positions(row, a)
        cached.append(logits(dense,row,pos,ci).cpu())
    results, selected = [], {}
    # Same validation grid for every arm. Shared zero-scale loss is reused.
    def evaluate(fitted, scale):
        total, n = 0., 0
        with repair_hook(student,a,fitted,scale):
            for row, t in zip(val,cached):
                z = logits(student,row,positions(row,a),ci)
                total += float(kl(z,t.cuda()).sum()); n += len(t)
        return total/n
    zero = evaluate(fits["signed"],0.)
    for name in BASES:
        scores = [(s,zero if s==0 else evaluate(fits[name],s)) for s in a.scales]
        best = min(scores,key=lambda p:(p[1],p[0]))
        selected[name] = best[0]
        for s,v in scores:
            results.append(dict(arm=name,scale=s,validation_kl=v))
        print("Selected from MMLU validation only", name,best,flush=True)
    pd.DataFrame(results).to_csv(a.out/"validation_scales.csv",index=False)
    E.write_json(path, selected)
    return selected


@torch.no_grad()
def oracle(a,dense,student,test,fits,choice):
    path=a.out/"oracle_questions.csv"
    if path.exists():
        table=pd.read_csv(path)
    else:
        rng=np.random.default_rng(123)
        indices=np.sort(rng.choice(len(test),min(len(test),a.oracle_n),replace=False))
        bases={n:torch.as_tensor(fits[n]["u"],device="cuda") for n in ALL_BASES}
        rows=[]
        for j,i in enumerate(indices):
            row=test[i]
            with capture(dense,a.layer) as d:
                td=logits(dense,row,[-1])[0]
                hd=d["h"][0,-1].float()
            with capture(student,a.layer) as b:
                zp=logits(student,row,[-1])[0]
                hp=b["h"][0,-1].float()
            e=hp-hd; radius=e.norm()
            if float(radius)<1e-8:
                raise RuntimeError("Zero original shift: cannot normalize oracle directions")
            dirs={}
            for name,u in bases.items():
                p=(e@u)@u.T
                if float(p.norm()) < 1e-10:
                    raise RuntimeError("Degenerate projected error; cannot normalize")
                dirs[name]=p/p.norm()
            # A: exact (up to BF16 casting) dense-relative L2 radius, different directions.
            patches={"anchor_dense":hd}
            for name,v in dirs.items():
                patches["equal_shift_"+name]=hd+radius*v
            # B: equal correction norm around the natural pruned state.
            for name,v in dirs.items():
                patches["equal_correction_"+name]=hp-a.oracle_alpha*radius*v
            patches["equal_correction_signed_reverse"]=hp+a.oracle_alpha*radius*dirs["signed"]
            def record(arm,z,h):
                pred=int(z[choice].argmax())
                rows.append(dict(id=row["id"],subject=row["subject"],arm=arm,
                    correct=int(pred==row["answer"]),prediction=pred,answer=row["answer"],
                    output_kl=float(kl(z,td)),choice_kl=float(kl(z[choice],td[choice])),
                    shift_sq=float((h-hd).square().sum()),dense_sq=float(hd.square().sum()),
                    correction_sq=float((h-hp).square().sum()),original_radius=float(radius),
                    shift_radius_ratio=float((h-hd).norm()/radius),
                    correction_radius_ratio=float((h-hp).norm()/radius)))
            record("pruned",zp,hp)
            for name,target in patches.items():
                actual={}
                def patch(mod,ins,out):
                    h=hidden(out).clone()
                    h[0,-1]=target.to(h.dtype)
                    actual["h"]=h[0,-1].float()
                    return replace(out,h)
                handle=student.model.layers[a.layer].register_forward_hook(patch)
                try:
                    z=logits(student,row,[-1])[0]
                    record(name,z,actual["h"])
                finally:
                    handle.remove()
            if (j+1)%16==0 or j+1==len(indices):
                print("Oracle diagnostic",j+1,"/",len(indices),flush=True)
        table=pd.DataFrame(rows)
        tmp=path.with_suffix(".tmp")
        table.to_csv(tmp,index=False);tmp.replace(path)
    output=[]; paired=[]
    base=table[table.arm=="pruned"]
    for name,g in table.groupby("arm",sort=False):
        ratio_col="shift_radius_ratio" if name.startswith("equal_shift") else "correction_radius_ratio"
        desired=1. if name.startswith("equal_shift") else a.oracle_alpha
        row=dict(arm=name,n=len(g),accuracy_pct=100*g.correct.mean(),
                 output_kl=g.output_kl.mean(),choice_kl=g.choice_kl.mean(),
                 local_nmse=g.shift_sq.sum()/g.dense_sq.sum(),
                 mean_shift_radius_ratio=g.shift_radius_ratio.mean(),
                 mean_correction_radius_ratio=g.correction_radius_ratio.mean())
        if name.startswith(("equal_shift","equal_correction")):
            row["max_norm_relative_error"]=float(np.max(np.abs(g[ratio_col]-desired)/desired))
        output.append(row)
        if name!="pruned":
            paired.append(dict(baseline="pruned",target=name,**E.paired_stats(base,g,"correct")))
    # Direct signed-vs-random and signed-vs-adverse paired comparisons.
    for group in ("equal_shift_","equal_correction_"):
        for name in ("random","adverse","error_pca","gradient_pca","fisher_pca"):
            base=table[table.arm==group+name]; target=table[table.arm==group+"signed"]
            paired.append(dict(baseline=group+name,target=group+"signed",
                               **E.paired_stats(base,target,"correct")))
    pd.DataFrame(output).to_csv(a.out/"oracle_comparison.csv",index=False)
    # BF16 hook insertion rounds the vectors. Record realized, not ideal radii.
    for row in output:
        if row.get("max_norm_relative_error",0)>0.02:
            print("WARNING: radius matching error >2%:",row["arm"],
                  row["max_norm_relative_error"],flush=True)
    pd.DataFrame(paired).to_csv(a.out/"oracle_paired_accuracy.csv",index=False)
    print(pd.DataFrame(output).to_string(index=False),flush=True)


def paired_ppl(src,target):
    b,t=pd.read_csv(src),pd.read_csv(target)
    assert np.array_equal(b.end_token,t.end_token) and np.array_equal(b.n_tokens,t.n_tokens)
    dn=t.nll.to_numpy()-b.nll.to_numpy(); count=b.n_tokens.to_numpy()
    # Contiguous 16-window blocks retain short-range dependence; conditional
    # on these fixed models, not uncertainty across training seeds.
    blocks=[np.arange(j,min(j+16,len(dn))) for j in range(0,len(dn),16)]
    bd=np.array([dn[x].sum() for x in blocks]);bn=np.array([count[x].sum() for x in blocks])
    rng=np.random.default_rng(42); ix=rng.integers(0,len(blocks),size=(3000,len(blocks)))
    r=100*np.expm1(bd[ix].sum(1)/bn[ix].sum(1))
    delta=dn.sum()/count.sum()
    return dict(n_tokens=int(count.sum()),relative_ppl_change_pct=float(100*np.expm1(delta)),
                ci_low_pct=float(np.percentile(r,2.5)),ci_high_pct=float(np.percentile(r,97.5)),
                block_windows=16)

def repair_eval(a,dense,student,tok,archive,manifest,fits,scales,choice):
    folder=a.out/"repair";folder.mkdir(exist_ok=True)
    # Dense reference data used only for evaluation metrics, not repair.
    import copy
    ma=copy.copy(a);ma.batch_size=1
    test=archive["test"]
    with torch.no_grad():
        refs={"mmlu":E.collect_probes(dense,tok,test,ma)}
        if a.ood:
            refs.update({task:E.collect_probes(dense,tok,manifest["probes"][task],a)
                         for task in E.TASKS})
    for name in BASES:
        dst=folder/name;dst.mkdir(exist_ok=True)
        if (dst/"summary.json").exists():
            continue
        print("Repair evaluation",name,"scale",scales[name],flush=True)
        with torch.no_grad(), repair_hook(student,a,fits[name],scales[name]):
            results=[]
            for i,row in enumerate(test):
                z=logits(student,row,[-1])[0]; p=int(z[choice].argmax())
                teacher=refs["mmlu"]["logits"][i].cuda().float()
                results.append(dict(id=row["id"],subject=row["subject"],correct=int(p==row["answer"]),
                                    prediction=p,answer=row["answer"],
                                    choice_kl=float(kl(z[choice],teacher[choice]))))
            df=pd.DataFrame(results);df.to_csv(dst/"mmlu_questions.csv",index=False)
            out={"scale":scales[name],"mmlu":{"accuracy_pct":100*float(df.correct.mean()),
                                              "choice_kl":float(df.choice_kl.mean())},"shift":{}}
            ms,_=E.shift_summary(student,tok,test,ma,dst,"mmlu",refs["mmlu"])
            out["mmlu"].update(ms)
            if a.ood:
                for task in ("hellaswag","piqa"):
                    out[task]=E.evaluate_mc(student,tok,manifest["choices"][task],a,dst,task)
                out["wikitext"]=E.evaluate_wiki(student,tok,manifest["wiki_ids"],a,dst)
                for task in E.TASKS:
                    out["shift"][task],_=E.shift_summary(student,tok,manifest["probes"][task],a,dst,task,refs[task])
        E.write_json(dst/"summary.json",out)
    comparison=pd.read_csv(a.original/"ood/comparison.csv")
    wanted=["arm","mmlu_accuracy_pct","mmlu_nmse","mmlu_output_kl"]
    if a.ood:
        wanted+=["hellaswag_accuracy_norm_pct","piqa_accuracy_norm_pct","wikitext_perplexity",
                 "hellaswag_nmse","piqa_nmse","wikitext_nmse"]
    result=comparison[wanted].to_dict("records")
    for name in BASES:
        v=read(folder/name/"summary.json")
        item=dict(arm="repair_"+name,mmlu_accuracy_pct=v["mmlu"]["accuracy_pct"],
                  mmlu_nmse=v["mmlu"]["nmse"],mmlu_output_kl=v["mmlu"]["output_kl"],
                  validation_scale=v["scale"])
        if a.ood:
            item.update(hellaswag_accuracy_norm_pct=v["hellaswag"]["accuracy_norm_pct"],
                        piqa_accuracy_norm_pct=v["piqa"]["accuracy_norm_pct"],
                        wikitext_perplexity=v["wikitext"]["perplexity"])
            item.update({task+"_nmse":v["shift"][task]["nmse"] for task in E.TASKS})
        result.append(item)
    pd.DataFrame(result).to_csv(a.out/"repair_comparison.csv",index=False)
    pairs=[]
    for name in BASES:
        for base in ("pruned","standard_ft","fisher_ft",*BASES):
            if base==name:continue
            for task,metric in [("mmlu","correct")]+([("hellaswag","correct_norm"),("piqa","correct_norm")] if a.ood else []):
                if base in BASES:
                    src=folder/base/f"{task}_questions.csv"
                elif task=="mmlu":
                    src=a.original/"mmlu"/E.ARM_FOLDERS[base]/"questions.csv"
                else:
                    src=a.original/"ood"/base/f"{task}_questions.csv"
                target=folder/name/f"{task}_questions.csv"
                pairs.append(dict(baseline=base,target=name,task=task,metric=metric,
                                  **E.paired_stats(pd.read_csv(src),pd.read_csv(target),metric)))
    pd.DataFrame(pairs).to_csv(a.out/"repair_paired_accuracy.csv",index=False)
    if a.ood:
        pp=[]
        for name in BASES:
            for base in ("pruned","standard_ft","fisher_ft",*BASES):
                if name==base:continue
                src=(folder/base if base in BASES else a.original/"ood"/base)/"wikitext_windows.csv"
                target=folder/name/"wikitext_windows.csv"
                pp.append(dict(baseline=base,target=name,**paired_ppl(src,target)))
        pd.DataFrame(pp).to_csv(a.out/"repair_paired_ppl.csv",index=False)
    print(pd.DataFrame(result).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,default=Path("/workspace/ood_fisher_run"))
    p.add_argument("--out",type=Path,default=Path("/workspace/directional_repair_run"))
    p.add_argument("--phase",choices=["all","oracle","repair"],default="all")
    p.add_argument("--layer",type=int,default=20)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--calibration",type=int,default=128)
    p.add_argument("--validation",type=int,default=64)
    p.add_argument("--positions",type=int,default=4)
    p.add_argument("--objective",choices=["vocab","choice"],default="vocab")
    p.add_argument("--ridge",type=float,default=.01)
    p.add_argument("--scales",nargs="+",type=float,default=[0.,.25,.5,1.,1.5])
    p.add_argument("--clip",type=float,default=.25)
    p.add_argument("--oracle-n",type=int,default=256)
    p.add_argument("--oracle-alpha",type=float,default=.25)
    p.add_argument("--ood",action="store_true",help="full original HellaSwag, PIQA, WikiText and shift probes")
    a=p.parse_args()
    assert 0<=a.layer<28 and 1<=a.rank<=min(a.calibration,1536)
    assert 1<=a.calibration<=1024 and 1<=a.validation<=128 and a.positions>0
    assert 0<a.oracle_alpha<=1 and 2<=a.oracle_n<=600 and a.ridge>0 and a.clip>=0
    assert 0. in a.scales and all(s>=0 for s in a.scales)
    a.original=a.original.resolve();a.out=a.out.resolve()
    assert a.out!=a.original and a.original not in a.out.parents
    archive,mask,manifest,ev=locked(a.original)
    for key in ("batch_size","logit_chunk","context","stride"):
        setattr(a,key,ev[key])
    a.out.mkdir(parents=True,exist_ok=True)
    spec={k:v for k,v in vars(a).items() if k not in ("out","original","phase","ood")}
    spec.update(model_revision=R.REV,torch_version=torch.__version__,
                inputs_sha256=ev["inputs_sha256"],mask_sha256=ev["mask_sha256"],
                manifest_sha256=ev["manifest_sha256"],
                original_eval_config_sha256=E.sha_file(a.original/"ood/eval_config.json"))
    E.lock_json(a.out/"config.json",spec)
    # Different output directories for MMLU-only vs full OOD repair evaluation.
    if a.phase in ("all","repair"):
        E.lock_json(a.out/"repair_eval_config.json",dict(ood=a.ood))
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(min(torch.get_num_threads(),8));R.seed()
    tok=AutoTokenizer.from_pretrained(R.MODEL,revision=R.REV)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    ci=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
    assert all(len(i)==1 for i in ci)
    choice=torch.tensor([i[0] for i in ci],device="cuda")
    train=restore(tok,archive,"auxiliary_train",a.calibration)
    val=restore(tok,archive,"validation",a.validation)
    assert not ({x["normalized_question"] for x in train}&{x["normalized_question"] for x in val})
    E.lock_json(a.out/"calibration_rows.json",dict(train=train,validation=val))
    dense=load_student()
    student=load_student(mask)
    fits=prepare_fit(a,dense,student,train,choice)
    if a.phase in ("all","oracle"):
        oracle(a,dense,student,archive["test"],fits,choice)
    if a.phase in ("all","repair"):
        scales=tune(a,dense,student,val,fits,choice)
        repair_eval(a,dense,student,tok,archive,manifest,fits,scales,choice)
    print("Complete:",a.out,flush=True)


if __name__=="__main__":
    main()
