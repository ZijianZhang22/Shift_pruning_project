"""Isolated LM-Fisher arm based on original run_recovery.py blob 2f2be95ca4f737e7d92dbdd51f6f273ba6ec2f1e.
Same training and evaluation, only Fisher coefficients in the regularizer are replaced.
"""
import argparse, copy, gc, gzip, hashlib, json, random, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from datasets import load_dataset
from scipy.stats import binomtest

MODEL='Qwen/Qwen2.5-1.5B'
REV='8faed761d45a263340a0528343f099c05c9a4323'
DATA_REV='c30699e8356da336a370243923dbaf21066bb9fe'
LAYERS=[6,13,20,26]
MASKS=['early_group','repo_group_matched','recent_group','gate_taylor','sap_mse','sap_pca','sap_fisher','joint_mse','joint_subspace','sequential_subspace']
EXTRA={'early_group':['mse','pca','fisher'],'repo_group_matched':['fisher'],'gate_taylor':['mse','pca','fisher'],'sap_mse':['mse'],'sap_pca':['pca'],'sap_fisher':['fisher'],'joint_mse':['mse'],'joint_subspace':['pca'],'sequential_subspace':['pca']}

def seed():
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)

def write_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)

def forward(m,row,layers=(),grad=False):
    net=m.get_base_model() if hasattr(m,'get_base_model') else m
    h={}; handles=[]
    def hook(k):
        def f(mod,inp,out):
            x=out[0] if isinstance(out,tuple) else out
            h[k]=x if grad else x[0,-1]
        return f
    for k in layers: handles.append(net.model.layers[k].register_forward_hook(hook(k)))
    try:
        ids=torch.tensor(row['input_ids'],device='cuda')[None,:]
        x=net.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,-1]
        z=net.lm_head(x).float()
        return z,h
    finally:
        for handle in handles: handle.remove()

def prune(m,mask):
    for layer,keep in zip(m.model.layers,mask):
        idx=torch.tensor(keep,dtype=torch.long)
        for name,axis in [('gate_proj',0),('up_proj',0),('down_proj',1)]:
            src=getattr(layer.mlp,name)
            w=src.weight.detach().index_select(axis,idx)
            dst=nn.Linear(w.shape[1],w.shape[0],bias=src.bias is not None,dtype=w.dtype)
            with torch.no_grad():
                dst.weight.copy_(w)
                if src.bias is not None: dst.bias.copy_(src.bias.index_select(0,idx) if axis==0 else src.bias)
            setattr(layer.mlp,name,dst)
        layer.mlp.intermediate_size=len(keep)
    m.config.intermediate_size=len(mask[0])
    return m

def ckl(s,t,T=1.):
    return F.kl_div(F.log_softmax(s/T,-1),F.softmax(t/T,-1),reduction='sum')*T*T

def score_metrics(x,y):
    # rows = identical prompts, columns = residual-stream dimensions
    x=x.float(); y=y.float()
    nmse=((x-y).square().sum()/x.square().sum().clamp_min(1e-12)).item()
    a=x-x.mean(0); b=y-y.mean(0)
    ka=a@a.T; kb=b@b.T
    cka=((ka*kb).sum()/(ka.norm()*kb.norm()).clamp_min(1e-12)).item()
    d=torch.cdist(x,x).square(); bw=d[d>0].median().clamp_min(1e-8) if (d>0).any() else torch.tensor(1.)
    mmd=(torch.exp(-d/bw).mean()+torch.exp(-torch.cdist(y,y).square()/bw).mean()-2*torch.exp(-torch.cdist(x,y).square()/bw).mean()).item()
    k=min(32,len(x)-1,x.shape[1])
    if k>0:
        _,_,u=torch.linalg.svd(a,full_matrices=False); _,_,v=torch.linalg.svd(b,full_matrices=False)
        sv=torch.linalg.svdvals(u[:k]@v[:k].T).clamp(0,1)
        angle=(1-sv.square()).mean().sqrt().item()
    else: angle=float('nan')
    return dict(nmse=nmse,one_minus_cka=1-cka,mmd2_biased=mmd,principal_angle_distance=angle)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',required=True); p.add_argument('--out',required=True)
    p.add_argument('--stage',choices=['all','base','gate','custom','cross'],default='all')
    p.add_argument('--masks',nargs='+',choices=MASKS); p.add_argument('--steps',type=int,default=400)
    p.add_argument('--test-limit',type=int,default=600); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--lm-fisher',required=True)
    a=p.parse_args(); assert a.steps==400 and a.test_limit==600
    assert a.stage=='custom' and a.masks==['repo_group_matched']
    archive=json.load(gzip.open(a.inputs,'rt'))
    masks=archive['masks']
    assert masks and set(masks).issubset(MASKS), 'Unknown or empty mask bundle'
    selected=a.masks or list(masks)
    assert set(selected).issubset(masks), 'Requested mask absent from input bundle'
    for name in masks:
        assert len(masks[name])==28 and all(len(k)==7168 and len(set(k))==7168 and min(k)>=0 and max(k)<8960 for k in masks[name]),name
    assert len({hashlib.sha256(json.dumps(masks[n]).encode()).hexdigest() for n in masks})==len(masks)
    plan=[]
    for name in selected:
        if a.stage in ('base','all'): plan.append((name,'base'))
        if a.stage=='all' or (a.stage=='gate' and name=='gate_taylor') or (a.stage=='custom' and name!='gate_taylor'):
            plan.extend((name,k) for k in EXTRA.get(name,[]))
    if a.stage=='cross':
        expected='2360e81342c6e896dc5f6f44484bfa6e25bc386f922c2efc5ac953a609eb07d1'
        assert hashlib.sha256(Path(a.inputs).read_bytes()).hexdigest()==expected, 'Cross arms require the original Fresh400 archive bytes'
        assert a.steps==400 and a.test_limit==600, 'Cross arms must match the original training budget and test set'
        assert set(selected)=={'sap_mse','sap_pca','sap_fisher'}, 'Cross stage requires exactly the three SAP masks'
        plan=[('sap_mse','pca'),('sap_mse','fisher'),('sap_pca','mse'),('sap_pca','fisher'),('sap_fisher','mse'),('sap_fisher','pca')]
    print('PLAN',plan,'optimizer steps',len(plan)*a.steps,flush=True)
    if a.dry_run:return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required'
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    config=dict(steps=a.steps,test_limit=a.test_limit,inputs_sha256=hashlib.sha256(Path(a.inputs).read_bytes()).hexdigest(),model_revision=REV,seed=42,lr=2e-4,rank=16,alpha=32,kd_weight=.25,temperature=2.,shift_weight=.1,fisher_source='wikitext_train_next_token',lm_fisher_sha256=hashlib.sha256(Path(a.lm_fisher).read_bytes()).hexdigest())
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text())==config,'Use a separate output directory for changed settings'
    write_json(out/'config.json',config)
    seed()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    ids=[tok.encode(' '+c,add_special_tokens=False) for c in 'ABCD']
    assert all(len(i)==1 for i in ids)
    choice=torch.tensor([i[0] for i in ids],device='cuda')
    test=archive['test'][:a.test_limit]
    def norm(q): return ' '.join(q.lower().split())
    testq={norm(r['question']) for r in archive['test']}
    def restore(split,manifest):
        ds=load_dataset('cais/mmlu','all',split=split,revision=DATA_REV)
        rows=[]; matches=0
        for m in manifest:
            r=dict(ds[int(m['source_index'])]); shift=(int(m['answer'])-int(r['answer']))%4
            if split!='auxiliary_train': assert shift==0
            opts=list(r['choices']); opts=opts[-shift:]+opts[:-shift] if shift else opts
            prompt='The following is a multiple-choice question. Choose the correct answer.\n\n'+r['question']+'\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABCD',opts))+'\nAnswer:'
            t=tok.encode(prompt,add_special_tokens=False); matches+=len(t)==m['n_tokens']
            assert norm(r['question']) not in testq and len(t)<=1024
            rows.append(dict(input_ids=t,answer=int(m['answer']),question=r['question']))
        print(split,'length matches',matches,len(rows),flush=True)
        return rows,matches
    train,tm=restore('auxiliary_train',archive['mc']['train'])
    val,vm=restore('validation',archive['mc']['validation'])
    assert not ({norm(r['question']) for r in train}&{norm(r['question']) for r in val})
    rng=np.random.default_rng(42); order=[]
    while len(order)<2*a.steps:order.extend(rng.permutation(len(train)).tolist())
    cpu=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    cpu.config.use_cache=False
    dense=copy.deepcopy(cpu).cuda().eval()
    for par in dense.parameters():par.requires_grad_(False)
    def cache(rows,layers,full=False):
        ch=[]; states={k:[] for k in layers}; logits=[]
        with torch.no_grad():
            for r in rows:
                z,h=forward(dense,r,layers); ch.append(z[choice].cpu())
                if full:logits.append(z.to(torch.bfloat16).cpu())
                for k in layers:states[k].append(h[k].float().cpu())
        return torch.stack(ch),{k:torch.stack(v) for k,v in states.items()},logits
    tc,th,_=cache(train,LAYERS)
    audit=dict(train_length_matches=tm,val_length_matches=vm,input_mode=archive.get('input_mode','historical'))
    if 'teacher_choice' in archive:
        old=torch.tensor(archive['teacher_choice'])
        audit.update(teacher_probability_mae=float((tc.softmax(-1)-old.softmax(-1)).abs().mean()),teacher_argmax_agreement=float((tc.argmax(-1)==old.argmax(-1)).float().mean()))
    write_json(out/'reproduction_audit.json',audit)
    # Fixed teacher PCA basis and diagonal choice-task Fisher, fit only on training rows.
    basis={}; fisher={}
    for k in LAYERS:
        x=th[k][:128]; _,_,v=torch.linalg.svd(x-x.mean(0),full_matrices=False); basis[k]=v[:96].T.cuda()
        fisher[k]=torch.zeros(x.shape[-1],device='cuda')
    for r in train[:128]:
        # Enable gradient through frozen teacher using the embedding output as leaf.
        handle=dense.model.embed_tokens.register_forward_hook(lambda m,i,o:o.detach().requires_grad_(True))
        try:
            z,h=forward(dense,r,LAYERS,True)
            loss=F.cross_entropy(z[choice][None,:],torch.tensor([r['answer']],device='cuda'))
            gs=torch.autograd.grad(loss,[h[k] for k in LAYERS])
            for k,g in zip(LAYERS,gs):fisher[k]+=g[0,-1].float().square()/128
        finally:handle.remove()
    for k in LAYERS:fisher[k]/=fisher[k].mean().clamp_min(1e-12)
    # Retain original MMLU Fisher for the evaluation metric; change ONLY training weights.
    with np.load(a.lm_fisher,allow_pickle=False) as raw:
        assert raw['layers'].tolist()==LAYERS
        weights=raw['weights']
    assert weights.shape==(len(LAYERS),th[LAYERS[0]].shape[-1])
    assert np.isfinite(weights).all() and (weights>=0).all() and np.allclose(weights.mean(axis=1),1.,atol=1e-5)
    lm_fisher={k:torch.from_numpy(weights[j]).float().cuda() for j,k in enumerate(LAYERS)}
    if not (out/'fisher_source_comparison.json').exists():
        write_json(out/'fisher_source_comparison.json',{str(k):{'cosine':float(F.cosine_similarity(fisher[k],lm_fisher[k],dim=0))} for k in LAYERS})
    all_layers=list(range(28))
    refc,refh,refz=cache(test,all_layers,True)
    def eval_model(m,folder):
        folder.mkdir(exist_ok=True,parents=True); m.eval(); rows=[]; states={k:[] for k in all_layers}
        with torch.no_grad():
            for i,r in enumerate(test):
                z,h=forward(m,r,all_layers); c=z[choice]; pred=int(c.argmax())
                rows.append(dict(id=r['id'],subject=r['subject'],domain=r['domain'],answer=r['answer'],prediction=pred,correct=int(pred==r['answer']),output_kl=float(ckl(z,refz[i].float().cuda())),choice_kl=float(ckl(c,refc[i].cuda()))))
                for k in all_layers:states[k].append(h[k].float().cpu())
        df=pd.DataFrame(rows); df.to_csv(folder/'questions.csv',index=False)
        df.groupby('domain').correct.mean().mul(100).to_csv(folder/'domain_accuracy.csv')
        layer=[]; fs=[]
        for k in all_layers:
            x=refh[k]; y=torch.stack(states[k]); layer.append(dict(layer=k,**score_metrics(x,y)))
            if k in LAYERS:fs.append(float(((x-y).square()*fisher[k].cpu()).mean()/(x.square()*fisher[k].cpu()).mean().clamp_min(1e-12)))
        ld=pd.DataFrame(layer); ld.to_csv(folder/'layer_shift.csv',index=False)
        result=dict(accuracy_pct=100*df.correct.mean(),pred_a_pct=100*(df.prediction==0).mean(),output_kl=df.output_kl.mean(),choice_kl=df.choice_kl.mean(),choice_fisher_shift=np.mean(fs),**ld.drop(columns='layer').mean().to_dict())
        return result
    if not (out/'dense'/'summary.json').exists():write_json(out/'dense'/'summary.json',eval_model(dense,out/'dense'))
    def regularizer(kind,h,i):
        vals=[]
        for k in LAYERS:
            t=th[k][i].cuda(); d=h[k].float()-t
            if kind=='pca': d=d@basis[k]; t=t@basis[k]
            if kind=='fisher': vals.append((d.square()*lm_fisher[k]).mean()/(t.square()*lm_fisher[k]).mean().clamp_min(1e-8))
            else: vals.append(d.square().mean()/t.square().mean().clamp_min(1e-8))
        return torch.stack(vals).mean()
    def paired(folder,baseline):
        x=pd.read_csv(baseline/'questions.csv').set_index('id'); y=pd.read_csv(folder/'questions.csv')
        d=y.correct.to_numpy()-x.loc[y.id,'correct'].to_numpy()
        groups=[np.flatnonzero(y.subject.to_numpy()==s) for s in y.subject.unique()]
        r=np.random.default_rng(42); b=[100*d[np.concatenate([r.choice(g,len(g),replace=True) for g in groups])].mean() for _ in range(3000)]
        w=int((d==1).sum()); l=int((d==-1).sum())
        return dict(gain_pp=100*d.mean(),ci_low=np.percentile(b,2.5),ci_high=np.percentile(b,97.5),mcnemar_p=binomtest(w,w+l,.5).pvalue if w+l else 1.)
    for name,kind in plan:
        folder=out/name/kind
        if (folder/'summary.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        seed(); base=prune(copy.deepcopy(cpu),masks[name]).cuda()
        pr=out/name/'pruned'
        if not (pr/'summary.json').exists():write_json(pr/'summary.json',eval_model(base,pr))
        m=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=['q_proj','v_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
        params=[x for x in m.parameters() if x.requires_grad]
        opt=torch.optim.AdamW(params,lr=2e-4)
        sched=get_cosine_schedule_with_warmup(opt,min(20,a.steps//10),a.steps)
        ck=folder/'checkpoint.pt'; start=0; history=[]
        if ck.exists():
            state=torch.load(ck,map_location='cpu',weights_only=False)
            set_peft_model_state_dict(m,state['adapter']); opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); start=state['step'];history=state['history']
        for step in range(start+1,a.steps+1):
            m.train();opt.zero_grad(set_to_none=True); total=0.
            for j in range(2):
                i=order[2*(step-1)+j];r=train[i]
                z,h=forward(m,r,LAYERS if kind!='base' else ()); c=z[choice]
                loss=F.cross_entropy(c[None,:],torch.tensor([r['answer']],device='cuda'))+.25*ckl(c,tc[i].cuda(),2.)
                if kind!='base':loss=loss+.1*regularizer(kind,h,i)
                assert torch.isfinite(loss)
                (loss/2).backward();total+=float(loss.detach())/2
            gn=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(gn)
            opt.step();sched.step()
            history.append(dict(step=step,loss=total,lr=opt.param_groups[0]['lr']))
            if step%50==0 or step==a.steps:
                m.eval()
                with torch.no_grad():history[-1]['val_accuracy']=100*np.mean([int(forward(m,r)[0][choice].argmax())==r['answer'] for r in val])
                tmp=ck.with_suffix('.tmp');torch.save(dict(step=step,adapter=get_peft_model_state_dict(m),optimizer=opt.state_dict(),scheduler=sched.state_dict(),history=history),tmp);tmp.replace(ck)
                pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
                print(name,kind,step,history[-1],flush=True)
        result=eval_model(m,folder);result.update(paired(folder,pr));m.save_pretrained(folder/'adapter')
        if kind!='base' and (out/name/'base'/'questions.csv').exists():result.update({'vs_base_'+k:v for k,v in paired(folder,out/name/'base').items()})
        write_json(folder/'summary.json',result)
        del m,base,opt,sched,params;gc.collect();torch.cuda.empty_cache()
        summarize(out)
    summarize(out)

def summarize(out):
    rows=[]
    for path in sorted(out.glob('**/summary.json')):
        rows.append(dict(arm=str(path.parent.relative_to(out)),**json.loads(path.read_text())))
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(out/'summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,7));ax.barh(df.arm,df.accuracy_pct);ax.set_xlabel('MMLU accuracy (%)');fig.tight_layout();fig.savefig(out/'accuracy.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()

