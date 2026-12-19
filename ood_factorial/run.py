"""Fixed-data five-pruner x four-recovery cross-benchmark experiment."""
import argparse,copy,gc,hashlib,json,math,random,shutil,sys,time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,get_cosine_schedule_with_warmup
from huggingface_hub import HfApi
from peft import LoraConfig,PeftModel,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"ood_fisher"))
import evaluate as E
import run_recovery as R
from data import (QWEN_SMALL,SMALL_REV,fresh_archive,mmlu_rows,ood_rows,digest,read_gz,write_gz)
from pruning import PRUNERS,validate,rank_fusion,group_taylor
from metrics import score_metrics,check_equivalence

MODELS={"qwen15":QWEN_SMALL,"qwen8":"Qwen/Qwen3-8B-Base","llama8":"meta-llama/Llama-3.1-8B","llama3":"meta-llama/Llama-3.2-3B"}
RECOVERIES=["base","mse","pca","fisher"]
LORA_TARGETS=["q_proj","v_proj","gate_proj","up_proj","down_proj"]

def clear():
    gc.collect();torch.cuda.empty_cache()

def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def save_pt(p,obj):
    tmp=p.with_suffix(".tmp");torch.save(obj,tmp);tmp.replace(p)

def load_pt(p):
    return torch.load(p,map_location="cpu",weights_only=False)

def model(a,mask=None):
    m=AutoModelForCausalLM.from_pretrained(a.model_id,revision=a.revision,torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",low_cpu_mem_usage=True)
    m.config.use_cache=False
    if mask is not None:
        # Original coupled gate/up output and down input slicing on CPU.
        m=R.prune(m,mask)
    return m.cuda().eval()

def original_group(a,archive):
    if not a.small or a.keep!=7168:return None
    candidates=[Path("/workspace/ood_fisher_run/repo_matched_inputs.json.gz")]
    candidates.extend(Path(x[0]) for x in a.reuse)
    for p in candidates:
        if not p.exists():continue
        d=read_gz(p)
        if d["mc"]==archive["mc"] and d["test"]==archive["test"] and "repo_group_matched" in d["masks"]:
            m=d["masks"]["repo_group_matched"]
            validate(m,a.layers,a.width,a.keep)
            if hashlib.sha256(json.dumps(m).encode()).hexdigest()!="dcc25e9c94b15cf9df6405675b39352541194b87a4c63e8e43439959699e7219":
                print("Skip GroupTaylor mask that differs from the previous fixed OOD run",p,flush=True)
                continue
            print("Reuse original GroupTaylor mask",p,flush=True)
            return m
    return None

def prepare_masks(a,rows):
    p=a.out/"masks.json.gz"
    if p.exists():
        d=read_gz(p); masks=d["masks"]
        for m in masks.values():validate(m,a.layers,a.width,a.keep)
        assert set(masks)==set(PRUNERS)
        assert d["model"]==a.model_id and d["revision"]==a.revision and d["keep"]==a.keep
        assert d["hashes"]=={k:digest(v) for k,v in masks.items()}
        return masks
    seed(42)
    archive=fresh_archive(ROOT)
    masks={}
    if a.small and a.keep==7168:
        masks={k:archive["masks"][k] for k in PRUNERS if k in archive["masks"] and k!="repo_group_matched"}
        group=original_group(a,archive)
        if group is not None:masks["repo_group_matched"]=group
    if len(masks)<len(PRUNERS):
        m=model(a);choice=torch.tensor(rows["choice_ids"],device="cuda")
        if "gate_taylor" not in masks:
            masks.update(rank_fusion(m,rows["train"],choice,a.keep,R))
        clear()
        if "repo_group_matched" not in masks:
            masks["repo_group_matched"]=group_taylor(m,rows["train"],choice,a.keep,a.group_chunk,R)
        del m;clear()
    assert set(masks)==set(PRUNERS)
    for v in masks.values():validate(v,a.layers,a.width,a.keep)
    hashes={k:digest(v) for k,v in masks.items()}
    assert len(set(hashes.values()))==len(hashes),"Identical masks; investigate rather than silently duplicate"
    if a.small and a.keep==7168:
        group_sha=hashlib.sha256(json.dumps(masks["repo_group_matched"]).encode()).hexdigest()
        print("GroupTaylor exact prior OOD mask match:",group_sha=="dcc25e9c94b15cf9df6405675b39352541194b87a4c63e8e43439959699e7219",flush=True)
    write_gz(p,dict(masks=masks,hashes=hashes,model=a.model_id,revision=a.revision,keep=a.keep,
                         calibration_ids=[r["id"] for r in rows["train"][:32]]))
    print("Locked masks",hashes,flush=True)
    return masks

def prepare_teacher(a,rows):
    """Cache teacher once, then release it before student optimization."""
    path=a.out/"teacher_train.pt"
    if path.exists():return load_pt(path)
    seed(42);m=model(a)
    for p in m.parameters():p.requires_grad_(False)
    choice=torch.tensor(rows["choice_ids"],device="cuda")
    logits=[];hs={k:[] for k in a.anchor_layers}
    with torch.no_grad():
        for j,r in enumerate(rows["train"]):
            z,h=R.forward(m,r,a.anchor_layers)
            logits.append(z[choice].cpu())
            for k in a.anchor_layers:hs[k].append(h[k].float().cpu())
            if (j+1)%128==0:print("Teacher train cache",j+1,flush=True)
    th={k:torch.stack(hs[k]) for k in a.anchor_layers}
    basis={}
    for k,x in th.items():
        xc=x[:128].cuda();xc=xc-xc.mean(0)
        _,_,v=torch.linalg.svd(xc,full_matrices=False);basis[k]=v[:96].T.cpu()
    fish={k:torch.zeros(th[k].shape[-1],device="cuda") for k in a.anchor_layers}
    for j,r in enumerate(rows["train"][:128]):
        handle=m.model.embed_tokens.register_forward_hook(lambda mod,ins,out:out.detach().requires_grad_(True))
        try:
            z,h=R.forward(m,r,a.anchor_layers,True)
            l=F.cross_entropy(z[choice][None,:],torch.tensor([r["answer"]],device="cuda"))
            gs=torch.autograd.grad(l,[h[k] for k in a.anchor_layers])
            for k,g in zip(a.anchor_layers,gs):fish[k]+=g[0,-1].float().square()/128
        finally:handle.remove()
        if (j+1)%16==0:print("Teacher Fisher",j+1,flush=True)
    fish={k:(v/v.mean().clamp_min(1e-12)).cpu() for k,v in fish.items()}
    result=dict(choice=torch.stack(logits),hidden=th,basis=basis,fisher=fish)
    save_pt(path,result);del m;clear()
    return result

def valid_reuses(a,archive,masks):
    """Explicit/auto historical 1.5B adapter reuse; no architecture transfer."""
    if not a.small or a.keep!=7168:return {}
    candidates=list(a.reuse)
    ip=Path("/workspace/ood_fisher_run/repo_matched_inputs.json.gz")
    tp=Path("/workspace/ood_fisher_run/mmlu")
    if ip.exists() and (tp/"config.json").exists():candidates.append([str(ip),str(tp)])
    found={}
    for ip,tp in candidates:
        ip,tp=Path(ip),Path(tp)
        if not ip.exists() or not (tp/"config.json").exists():
            raise ValueError(f"Missing reuse input/training: {ip}, {tp}")
        d=read_gz(ip);cfg=json.loads((tp/"config.json").read_text())
        expected=dict(steps=a.steps,test_limit=600,inputs_sha256=E.sha_file(ip),model_revision=a.revision,
                      seed=a.seed,lr=2e-4,rank=16,alpha=32,kd_weight=.25,temperature=2.,shift_weight=.1)
        # Reject sweep, layer-aware, LM-source and other modified objectives.
        if cfg!=expected or d["test"]!=archive["test"] or d["mc"]!=archive["mc"]:
            print("Skip nonmatching reuse source",str(tp),flush=True);continue
        for pruner,mask in masks.items():
            if d["masks"].get(pruner)!=mask:continue
            for kind in RECOVERIES:
                src=tp/pruner/kind
                adapter=src/"adapter"
                if (src/"summary.json").exists() and (adapter/"adapter_config.json").exists() and any((adapter/n).exists() for n in ("adapter_model.safetensors","adapter_model.bin")):
                    found[(pruner,kind)]=src
    return found

def reuse_adapter(a,folder,src):
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/"adapter"
    if dst.exists():shutil.rmtree(dst)
    shutil.copytree(src/"adapter",dst)
    if (src/"training.csv").exists():shutil.copyfile(src/"training.csv",folder/"training.csv")
    E.write_json(folder/"trained.json",dict(source=str(src),reused=True,steps=a.steps,
        adapter_sha={p.name:E.sha_file(p) for p in dst.iterdir() if p.is_file()}))

def train_arm(a,pruner,kind,mask,rows,teacher):
    folder=a.out/"training"/pruner/kind;folder.mkdir(parents=True,exist_ok=True)
    if (folder/"trained.json").exists():return
    seed(a.seed);base=model(a,mask)
    m=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=LORA_TARGETS,task_type="CAUSAL_LM"))
    if a.gradient_checkpointing:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        m.enable_input_require_grads()
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-4)
    sched=get_cosine_schedule_with_warmup(opt,min(20,a.steps//10),a.steps)
    choice=torch.tensor(rows["choice_ids"],device="cuda")
    th=teacher["hidden"];tc=teacher["choice"]
    basis={k:v.cuda() for k,v in teacher["basis"].items()}
    fisher={k:v.cuda() for k,v in teacher["fisher"].items()}
    rng=np.random.default_rng(a.seed);order=[]
    while len(order)<2*a.steps:order.extend(rng.permutation(len(rows["train"])).tolist())
    ck=folder/"checkpoint.pt";start=0;history=[]
    if ck.exists():
        st=load_pt(ck);set_peft_model_state_dict(m,st["adapter"])
        opt.load_state_dict(st["optimizer"]);sched.load_state_dict(st["scheduler"]);start=st["step"];history=st["history"];del st
    start_time=time.time()
    for step in range(start+1,a.steps+1):
        m.train();opt.zero_grad(set_to_none=True);total=0.
        for j in range(2):
            i=order[2*(step-1)+j];r=rows["train"][i]
            z,h=R.forward(m,r,a.anchor_layers if kind!="base" else ())
            c=z[choice]
            l=F.cross_entropy(c[None,:],torch.tensor([r["answer"]],device="cuda"))+.25*R.ckl(c,tc[i].cuda(),2.)
            if kind!="base":
                losses=[]
                for k in a.anchor_layers:
                    t=th[k][i].cuda();d=h[k].float()-t
                    if kind=="pca":d=d@basis[k];t=t@basis[k]
                    if kind=="fisher":
                        losses.append((d.square()*fisher[k]).mean()/(t.square()*fisher[k]).mean().clamp_min(1e-8))
                    else:losses.append(d.square().mean()/t.square().mean().clamp_min(1e-8))
                l=l+.1*torch.stack(losses).mean()
            assert torch.isfinite(l)
            (l/2).backward();total+=float(l.detach())/2
        gn=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(gn)
        opt.step();sched.step();history.append(dict(step=step,loss=total,lr=opt.param_groups[0]["lr"]))
        if step%50==0 or step==a.steps:
            m.eval()
            with torch.no_grad():
                history[-1]["val_accuracy"]=100*float(np.mean([int(R.forward(m,r)[0][choice].argmax())==r["answer"] for r in rows["validation"]]))
            save_pt(ck,dict(step=step,adapter=get_peft_model_state_dict(m),optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(),history=history))
            pd.DataFrame(history).to_csv(folder/"training.csv",index=False)
            print(pruner,kind,history[-1],flush=True)
    m.save_pretrained(folder/"adapter")
    E.write_json(folder/"trained.json",dict(reused=False,steps=a.steps,elapsed_s=time.time()-start_time,
        adapter_sha={p.name:E.sha_file(p) for p in (folder/"adapter").iterdir() if p.is_file()}))
    ck.unlink(missing_ok=True)
    del m,base,opt,sched,params;clear()

def verify_completed(folder):
    meta=json.loads((folder/"trained.json").read_text())
    actual={p.name:E.sha_file(p) for p in (folder/"adapter").iterdir() if p.is_file()}
    assert meta["adapter_sha"]==actual
    return actual

@torch.no_grad()
def mmlu_eval(a,m,rows,ref,teacher,folder):
    choice=torch.tensor(rows["choice_ids"],device="cuda")
    data=[];hs={k:[] for k in range(a.layers)}
    for i,r in enumerate(rows["test"]):
        z,h=R.forward(m,r,range(a.layers))
        p=int(z[choice].argmax());t=ref["logits"][i].cuda().float()
        data.append(dict(id=r["id"],subject=r["subject"],domain=r["domain"],answer=r["answer"],
                         prediction=p,correct=int(p==r["answer"]),output_kl=float(R.ckl(z,t)),
                         choice_kl=float(R.ckl(z[choice],t[choice]))))
        for k in range(a.layers):hs[k].append(h[k].float().cpu())
    df=pd.DataFrame(data);df.to_csv(folder/"mmlu_questions.csv",index=False)
    df.groupby("domain").correct.mean().mul(100).to_csv(folder/"mmlu_domain_accuracy.csv")
    ld=[];fs=[]
    for k in range(a.layers):
        x=ref["hidden"][k];y=torch.stack(hs[k]);ld.append(dict(layer=k,**E.score_metrics(x,y)))
        if k in a.anchor_layers:
            f=teacher["fisher"][k]
            fs.append(float(((x-y).square()*f).mean()/(x.square()*f).mean().clamp_min(1e-12)))
    ld=pd.DataFrame(ld);ld.to_csv(folder/"mmlu_layer_shift.csv",index=False)
    return dict(accuracy_pct=100*float(df.correct.mean()),output_kl=float(df.output_kl.mean()),choice_kl=float(df.choice_kl.mean()),
                choice_fisher_shift=float(np.mean(fs)),**{k:float(v) for k,v in ld.drop(columns="layer").mean().items()})

def eval_arm(a,tok,m,rows,ood,teacher,refs,folder,arm):
    p=folder/"summary.json"
    if p.exists():return
    folder.mkdir(parents=True,exist_ok=True)
    print("Evaluating",arm,flush=True)
    out=dict(mmlu=mmlu_eval(a,m,rows,refs["mmlu"],teacher,folder),shift={})
    for task in ("hellaswag","piqa"):
        out[task]=E.evaluate_mc(m,tok,ood["choices"][task],a,folder,task)
    out["wikitext"]=E.evaluate_wiki(m,tok,ood["wiki_ids"],a,folder)
    out["wikitext"]["bits_per_corpus_byte"]=out["wikitext"]["nll_per_token"]*out["wikitext"]["n_tokens"]/(math.log(2)*ood["wiki_bytes"])
    for task in E.TASKS:
        out["shift"][task],_=E.shift_summary(m,tok,ood["probes"][task],a,folder,task,refs[task])
    E.write_json(p,out)

def evaluation(a,tok,masks,rows,teacher):
    op=a.out/"ood_manifest.json.gz"
    if op.exists():ood=read_gz(op)
    else:ood=ood_rows(tok,a.small,E);write_gz(op,ood)
    path=a.out/"dense_refs.pt";folder=a.out/"eval";folder.mkdir(exist_ok=True)
    if not path.exists():
        dense=model(a);ma=copy.copy(a);ma.batch_size=1
        refs={"mmlu":E.collect_probes(dense,tok,rows["test"],ma)}
        refs.update({task:E.collect_probes(dense,tok,ood["probes"][task],a) for task in E.TASKS})
        save_pt(path,refs)
        eval_arm(a,tok,dense,rows,ood,teacher,refs,folder/"dense","dense")
        del dense;clear()
    else:
        refs=load_pt(path)
        if not (folder/"dense"/"summary.json").exists():
            dense=model(a);eval_arm(a,tok,dense,rows,ood,teacher,refs,folder/"dense","dense");del dense;clear()
    for pruner in a.pruners:
        for kind in ["pruned",*a.recoveries]:
            dst=folder/pruner/kind
            if (dst/"summary.json").exists():continue
            src=a.out/"training"/pruner/kind
            if kind!="pruned" and not (src/"trained.json").exists():
                print("Missing trained arm, skipping",pruner,kind,flush=True);continue
            if kind!="pruned":verify_completed(src)
            m=model(a,masks[pruner])
            if kind!="pruned":m=PeftModel.from_pretrained(m,src/"adapter",is_trainable=False).eval()
            eval_arm(a,tok,m,rows,ood,teacher,refs,dst,pruner+"/"+kind)
            del m;clear()
            summarize(a,paired=False)
    summarize(a)

def summarize(a,paired=True):
    records=[];folders={}
    for p in sorted((a.out/"eval").glob("**/summary.json")):
        rel=str(p.parent.relative_to(a.out/"eval"))
        pruner,kind=("dense","none") if rel=="dense" else rel.split("/")
        v=json.loads(p.read_text());folders[(pruner,kind)]=p.parent
        row=dict(model=a.model_id,pruner=pruner,recovery=kind,arm=rel,params_retained_ffn=(a.width if pruner=="dense" else a.keep),
                 ffn_prune_ratio=(0. if pruner=="dense" else 1-a.keep/a.width))
        row.update({f"mmlu_{k}":val for k,val in v["mmlu"].items()})
        for task in E.TASKS:
            row.update({f"{task}_{k}":val for k,val in v[task].items()})
            row.update({f"{task}_{k}":val for k,val in v["shift"][task].items()})
        records.append(row)
    if not records:return
    pd.DataFrame(records).to_csv(a.out/"comparison.csv",index=False)
    if not paired:return
    # Effect sizes against pruned, ordinary FT and same-recovery GroupTaylor.
    pairs=[];pp=[]
    def paired_ppl(b,t):
        x,y=pd.read_csv(b/"wikitext_windows.csv"),pd.read_csv(t/"wikitext_windows.csv")
        assert np.array_equal(x.end_token,y.end_token) and np.array_equal(x.n_tokens,y.n_tokens)
        g=y.nll.to_numpy()-x.nll.to_numpy();n=x.n_tokens.to_numpy()
        blocks=[np.arange(i,min(i+16,len(g))) for i in range(0,len(g),16)]
        d=np.array([g[i].sum() for i in blocks]);c=np.array([n[i].sum() for i in blocks])
        ix=np.random.default_rng(42).integers(0,len(blocks),size=(3000,len(blocks)))
        q=100*np.expm1(d[ix].sum(1)/c[ix].sum(1))
        return dict(relative_ppl_change_pct=float(100*np.expm1(g.sum()/n.sum())),ci_low_pct=float(np.percentile(q,2.5)),ci_high_pct=float(np.percentile(q,97.5)),n_tokens=int(n.sum()))
    for (pruner,kind),target in folders.items():
        if pruner=="dense":continue
        baselines=[("dense","none"),(pruner,"pruned"),(pruner,"base"),("repo_group_matched",kind)]
        if kind=="pruned":baselines=[("dense","none"),("repo_group_matched","pruned")]
        elif kind=="base":baselines=[("dense","none"),(pruner,"pruned"),("repo_group_matched","base")]
        for baseline in dict.fromkeys(baselines):
            if baseline==(pruner,kind) or baseline not in folders:continue
            b=folders[baseline];common=dict(model=a.model_id,baseline="/".join(baseline),target=pruner+"/"+kind)
            for task,metric in [("mmlu","correct"),("hellaswag","correct_norm"),("piqa","correct_norm")]:
                pairs.append(dict(**common,task=task,metric=metric,**E.paired_stats(pd.read_csv(b/f"{task}_questions.csv"),pd.read_csv(target/f"{task}_questions.csv"),metric)))
            pp.append(dict(**common,**paired_ppl(b,target)))
    pd.DataFrame(pairs).to_csv(a.out/"paired_accuracy.csv",index=False)
    pd.DataFrame(pp).to_csv(a.out/"paired_ppl.csv",index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=list(MODELS),default="qwen15")
    p.add_argument("--revision",default=None)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=["all","prepare","train","eval"],default="all")
    p.add_argument("--pruners",nargs="+",choices=PRUNERS,default=PRUNERS)
    p.add_argument("--recoveries",nargs="+",choices=RECOVERIES,default=RECOVERIES)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--ratio",type=float,default=.2)
    p.add_argument("--align",type=int,default=128)
    p.add_argument("--group-chunk",type=int,default=None)
    p.add_argument("--gradient-checkpointing",action="store_true")
    p.add_argument("--reuse",nargs=2,action="append",default=[],metavar=("INPUTS","TRAINING"))
    p.add_argument("--batch-size",type=int,default=None)
    p.add_argument("--logit-chunk",type=int,default=32)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    assert a.steps>0 and 0<a.ratio<1 and a.align>0 and a.logit_chunk>0
    assert len(set(a.pruners))==len(a.pruners) and len(set(a.recoveries))==len(a.recoveries)
    a.model_id=MODELS[a.model];a.small=(a.model=="qwen15");a.context=1024;a.stride=512
    a.batch_size=a.batch_size or (4 if a.small else 2);assert a.batch_size>0
    if (a.out/"config.json").exists():
        saved=json.loads((a.out/"config.json").read_text());rev=saved["revision"]
        assert a.revision in (None,rev)
        a.revision=rev
    else:a.revision=a.revision or (SMALL_REV if a.small else HfApi().model_info(a.model_id).sha)
    if a.small:assert a.revision==SMALL_REV
    config=AutoConfig.from_pretrained(a.model_id,revision=a.revision)
    a.layers=int(config.num_hidden_layers);a.width=int(config.intermediate_size)
    a.keep=int(round(a.width*(1-a.ratio)/a.align)*a.align)
    assert 0<a.keep<a.width
    a.anchor_layers=[round(k*(a.layers-1)/27) for k in [6,13,20,26]]
    a.group_chunk=a.group_chunk or (a.layers if a.small else 8)
    assert a.group_chunk>0
    import transformers,peft
    spec=dict(model=a.model_id,revision=a.revision,layers=a.layers,width=a.width,keep=a.keep,
              ratio_requested=a.ratio,ratio_actual=1-a.keep/a.width,align=a.align,
              anchor_layers=a.anchor_layers,steps=a.steps,seed=a.seed,group_chunk=a.group_chunk,
              gradient_checkpointing=a.gradient_checkpointing,batch_size=a.batch_size,
              logit_chunk=a.logit_chunk,context=a.context,stride=a.stride,torch=torch.__version__,
              transformers=transformers.__version__,peft=peft.__version__,
              shift_metric="gram_top32_equivalent_to_svd",fresh_lock=json.loads((ROOT/"fresh_data_lock.json").read_text()))
    E.lock_json(a.out/"config.json",spec)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(min(torch.get_num_threads(),8))
    check_equivalence(R.score_metrics)
    E.score_metrics=lambda x,y:score_metrics(x,y,R.score_metrics)
    print("MODEL",a.model_id,a.revision,"FFN",a.width,"->",a.keep,"layers",a.anchor_layers,
          "GPU",torch.cuda.get_device_name(0),flush=True)
    tok=AutoTokenizer.from_pretrained(a.model_id,revision=a.revision)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    rpath=a.out/"mmlu_rows.json.gz"
    if rpath.exists():rows=read_gz(rpath)
    else:rows=mmlu_rows(ROOT,tok,a.small);write_gz(rpath,rows)
    masks=prepare_masks(a,rows)
    E.lock_json(a.out/"data_provenance.json",dict(mmlu_rows_sha256=E.sha_file(rpath),
         mask_file_sha256=E.sha_file(a.out/"masks.json.gz"),mask_semantic_sha={k:digest(v) for k,v in masks.items()}))
    if a.phase=="prepare":return
    teacher=prepare_teacher(a,rows)
    if a.phase in ("all","train"):
        reusable=valid_reuses(a,fresh_archive(ROOT),masks)
        for pruner in a.pruners:
            for kind in a.recoveries:
                folder=a.out/"training"/pruner/kind
                if not (folder/"trained.json").exists():
                    if (pruner,kind) in reusable:reuse_adapter(a,folder,reusable[pruner,kind])
                    else:train_arm(a,pruner,kind,masks[pruner],rows,teacher)
                verify_completed(folder)
    if a.phase in ("all","eval"):evaluation(a,tok,masks,rows,teacher)
    if a.phase in ("all","eval"):
        missing=[f"{pruner}/{kind}" for pruner in a.pruners for kind in ["pruned",*a.recoveries]
                 if not (a.out/"eval"/pruner/kind/"summary.json").exists()]
        if missing:
            print("INCOMPLETE: missing requested evaluation arms:",missing,flush=True)
        else:print("Complete requested evaluations",a.out,flush=True)
    else:print("Complete",a.phase,a.out,flush=True)
if __name__=="__main__":main()
