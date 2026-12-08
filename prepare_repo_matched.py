"""Only change pruning criterion. Preserve all Fresh400 prompts and training manifests."""
import argparse, gzip, hashlib, json, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch_pruning as tp
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from run_recovery import MODEL, REV, DATA_REV, seed, forward

EXPECTED="2360e81342c6e896dc5f6f44484bfa6e25bc386f922c2efc5ac953a609eb07d1"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",default="/workspace/fresh_inputs.json.gz")
    p.add_argument("--out",default="/workspace/repo_matched_inputs.json.gz")
    p.add_argument("--historical-mask",default=None)
    a=p.parse_args()
    raw=Path(a.inputs).read_bytes()
    actual_sha=hashlib.sha256(raw).hexdigest()
    archive=json.loads(gzip.decompress(raw))
    lock=json.loads(Path(__file__).with_name("fresh_data_lock.json").read_text())
    def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
    assert digest(archive["test"])==lock["test_sha256"],"Test prompts, labels or order differ from Fresh400"
    assert digest(archive["mc"])==lock["mc_sha256"],"Training or validation manifest differs from Fresh400"
    print("Exact Fresh400 test and train/validation semantic hashes verified",flush=True)
    assert len(archive["test"])==600 and len(archive["mc"]["train"])==1024 and len(archive["mc"]["validation"])==128
    assert archive["calibration_count"]==32
    name="early_group" if a.historical_mask else "repo_group_matched"
    if Path(a.out).exists():
        with gzip.open(a.out,"rt") as f: saved=json.load(f)
        assert saved["parent_sha256"]==EXPECTED and name in saved["masks"]
        assert saved["test"]==archive["test"] and saved["mc"]==archive["mc"]
        print("Reusing locked input",a.out,flush=True);return
    if a.historical_mask:
        with gzip.open(a.historical_mask,"rt") as f: old=json.load(f)
        mask=old["mask"]
        assert old["model_revision"]==REV
        assert hashlib.sha256(json.dumps(mask).encode()).hexdigest()=="4e9bc15ccb58c0f6698fbd69fc9f63e6af2b6aae1619c261b2aea1ed847de560"
        note="Exact archived early Torch-Pruning mask; original WikiText calibration differs from Fresh400"
    else:
        seed()
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
        ds=load_dataset("cais/mmlu","all",split="auxiliary_train",revision=DATA_REV)
        choice_ids=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
        assert all(len(x)==1 for x in choice_ids)
        choice=torch.tensor([x[0] for x in choice_ids],device="cuda")
        m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
        m.config.use_cache=False
        for w in m.parameters(): w.requires_grad_(False)
        for layer in m.model.layers:
            for mod in [layer.mlp.gate_proj,layer.mlp.up_proj,layer.mlp.down_proj]:
                mod.weight.requires_grad_(True)
        # Use the official dependency graph for each independent SwiGLU FFN.
        # A local FFN graph contains exactly gate/up output and down input coupling.
        groups=[]
        for l in m.model.layers:
            example=torch.randn(1,4,m.config.hidden_size,device="cuda",dtype=torch.bfloat16)
            dg=tp.DependencyGraph().build_dependency(l.mlp,example_inputs=example)
            g=dg.get_pruning_group(l.mlp.gate_proj,tp.prune_linear_out_channels,idxs=list(range(8960)))
            # A full-width group is for scoring only, not actually pruned.
            modules={id(item.dep.target.module) for item in g}
            assert all(id(mod) in modules for mod in [l.mlp.gate_proj,l.mlp.up_proj,l.mlp.down_proj]),"Missing SwiGLU dependency"
            groups.append(g)
        m.zero_grad(set_to_none=True)
        # Same 32 training examples and MC-CE objective as prepare_fresh.py.
        # GroupTaylor uses accumulated parameter gradients rather than activation gradients.
        for j,row in enumerate(archive["mc"]["train"][:32]):
            r=ds[int(row["source_index"])]
            assert int(r["answer"])==int(row["answer"])
            prompt="The following is a multiple-choice question. Choose the correct answer.\n\n"+r["question"]+"\n"+"\n".join(f"{c}. {v}" for c,v in zip("ABCD",r["choices"]))+"\nAnswer:"
            ids=tok.encode(prompt,add_special_tokens=False)
            assert len(ids)==row["n_tokens"]
            z,_=forward(m,{"input_ids":ids})
            (F.cross_entropy(z[choice][None,:],torch.tensor([int(r["answer"])],device="cuda"))/32).backward()
            if (j+1)%8==0: print("GroupTaylor calibration",j+1,32,flush=True)
        importance=tp.importance.GroupTaylorImportance(group_reduction="sum",multivariable=False)
        mask=[]
        for i,g in enumerate(groups):
            scores=importance(g)
            assert scores is not None and scores.numel()==8960 and torch.isfinite(scores).all()
            keep=scores.float().topk(7168).indices.sort().values.cpu().tolist()
            mask.append(keep)
            print("GroupTaylor layer",i,"retained",len(keep),flush=True)
        note="Official torch-pruning 1.6.1 GroupTaylorImportance(sum,multivariable=False), layer-local, same 32 MC-CE calibration examples as Fresh400. Not original WikiText-calibrated mask."
        del groups,g,dg,m
        gc.collect();torch.cuda.empty_cache()
    assert len(mask)==28 and all(len(k)==7168 and len(set(k))==7168 and min(k)>=0 and max(k)<8960 for k in mask)
    # Keep original masks in bundle so results can be checked against identical input data.
    archive["masks"][name]=mask
    archive.setdefault("method_notes",{})[name]=note
    archive["parent_sha256"]=EXPECTED
    archive["actual_source_sha256"]=actual_sha
    archive["input_mode"]="repo_group_controlled_v1"
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:json.dump(archive,f,separators=(",",":"))
    tmp.replace(path)
    print("Saved",path,"mask_sha256",hashlib.sha256(json.dumps(mask).encode()).hexdigest(),flush=True)
if __name__=="__main__":main()
