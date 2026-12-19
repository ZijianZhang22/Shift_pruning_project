"""Port exactly the controlled Fresh400 rank fusion and official GroupTaylor."""
import gc
import numpy as np
import torch
import torch.nn.functional as F
import torch_pruning as tp

PRUNERS=["repo_group_matched","gate_taylor","sap_mse","sap_pca","sap_fisher"]

def validate(mask,n,width,keep):
    assert len(mask)==n
    assert all(len(x)==keep and len(set(x))==keep and min(x)>=0 and max(x)<width for x in mask)

def rank_fusion(model,train,choice,keep,R):
    layers=model.model.layers;n=len(layers);width=layers[0].mlp.down_proj.in_features
    for p in model.parameters():p.requires_grad_(False)
    energy=torch.zeros(n,width,device="cuda");taylor=torch.zeros_like(energy)
    fisher=torch.zeros_like(energy);projected=torch.zeros_like(energy);act=torch.zeros_like(energy)
    current={};handles=[]
    for k,l in enumerate(layers):
        w=l.mlp.down_proj.weight.detach().float()
        energy[k]=w.square().sum(0)
        _,u=torch.linalg.eigh(w@w.T)
        projected[k]=(u[:,-32:].T@w).square().sum(0)
        del w,u
        def hook(mod,ins,key=k):current[key]=ins[0]
        handles.append(l.mlp.down_proj.register_forward_pre_hook(hook))
    emb=model.model.embed_tokens.register_forward_hook(lambda m,i,o:o.detach().requires_grad_(True))
    try:
        for j,r in enumerate(train[:32]):
            z,_=R.forward(model,r)
            loss=F.cross_entropy(z[choice][None,:],torch.tensor([r["answer"]],device="cuda"))
            xs=[current[k] for k in range(n)]
            gs=torch.autograd.grad(loss,xs)
            for k,(x,g) in enumerate(zip(xs,gs)):
                x=x.detach().float();g=g.detach().float()
                act[k]+=x.square().mean((0,1))
                taylor[k]+=(x*g).sum((0,1)).abs()
                fisher[k]+=(x*g).square().sum((0,1))
            current.clear()
            print("Activation calibration",j+1,32,flush=True) if (j+1)%8==0 else None
    finally:
        emb.remove()
        for h in handles:h.remove()
    def rank(x):return x.argsort(dim=-1).argsort(dim=-1).float()/(width-1)
    t=rank(taylor);e=rank(act*energy);s=rank(act*projected);f=rank(fisher)
    scores={"gate_taylor":t,"sap_mse":t+e,"sap_pca":t+s,"sap_fisher":t+f}
    return {key:score.topk(keep,dim=-1).indices.sort(dim=-1).values.cpu().tolist() for key,score in scores.items()}

def group_taylor(model,train,choice,keep,chunk,R):
    """Official TP local SwiGLU group scoring, layer chunks preserve criterion."""
    layers=model.model.layers;n=len(layers);width=layers[0].mlp.down_proj.in_features
    mask=[];importance=tp.importance.GroupTaylorImportance(group_reduction="sum",multivariable=False)
    for p in model.parameters():p.requires_grad_(False)
    for first in range(0,n,chunk):
        selected=list(range(first,min(first+chunk,n)));groups=[]
        for k in selected:
            l=layers[k]
            for mod in [l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj]:
                mod.weight.requires_grad_(True)
            ex=torch.randn(1,4,model.config.hidden_size,device="cuda",dtype=torch.bfloat16)
            dg=tp.DependencyGraph().build_dependency(l.mlp,example_inputs=ex)
            g=dg.get_pruning_group(l.mlp.gate_proj,tp.prune_linear_out_channels,idxs=list(range(width)))
            modules={id(item.dep.target.module) for item in g}
            assert all(id(mod) in modules for mod in [l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj])
            groups.append(g)
        model.zero_grad(set_to_none=True)
        for j,r in enumerate(train[:32]):
            z,_=R.forward(model,r)
            (F.cross_entropy(z[choice][None,:],torch.tensor([r["answer"]],device="cuda"))/32).backward()
            if (j+1)%8==0:print("GroupTaylor",selected[0],selected[-1],j+1,32,flush=True)
        for k,g in zip(selected,groups):
            scores=importance(g)
            assert scores is not None and scores.numel()==width and torch.isfinite(scores).all()
            mask.append(scores.float().topk(keep).indices.sort().values.cpu().tolist())
        model.zero_grad(set_to_none=True)
        for k in selected:
            l=layers[k]
            for mod in [l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj]:mod.weight.requires_grad_(False)
        del groups,g,dg
        gc.collect();torch.cuda.empty_cache()
    return mask
