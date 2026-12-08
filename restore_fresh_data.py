"""Rebuild ONLY the exact Fresh400 data; fail closed on hash mismatch."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset
from prepare_fresh import SUBJECTS
from run_recovery import MODEL,REV,DATA_REV

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="/workspace/fresh_inputs.json.gz")
    a=p.parse_args()
    path=Path(a.out)
    lock=json.loads(Path(__file__).with_name("fresh_data_lock.json").read_text())
    def check(x):
        assert digest(x["test"])==lock["test_sha256"],"Test data hash mismatch"
        assert digest(x["mc"])==lock["mc_sha256"],"Train/validation hash mismatch"
        assert x["calibration_count"]==32
    if path.exists():
        with gzip.open(path,"rt") as f: x=json.load(f)
        check(x)
        print("Existing data verified:",path,flush=True);return
    rng=np.random.default_rng(42)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    def norm(q):return " ".join(q.lower().split())
    def encode(r):
        prompt="The following is a multiple-choice question. Choose the correct answer.\n\n"+r["question"]+"\n"+"\n".join(f"{c}. {v}" for c,v in zip("ABCD",r["choices"]))+"\nAnswer:"
        return tok.encode(prompt,add_special_tokens=False)
    test=[];used=set()
    ds=load_dataset("cais/mmlu","all",split="test",revision=DATA_REV)
    for subject,domain in SUBJECTS.items():
        pool=[i for i,s in enumerate(ds["subject"]) if s==subject]
        selected=0
        for i in rng.permutation(pool):
            r=ds[int(i)];t=encode(r);q=norm(r["question"])
            if q in used or len(t)>1024:continue
            used.add(q);test.append(dict(id=f"{subject}:{int(i)}",subject=subject,domain=domain,answer=int(r["answer"]),input_ids=t,question=r["question"]))
            selected+=1
            if selected==100:break
        assert selected==100,subject
    del ds
    def sample(split,n):
        ds=load_dataset("cais/mmlu","all",split=split,revision=DATA_REV)
        rows=[]
        for i in rng.permutation(len(ds)):
            r=ds[int(i)];q=norm(r["question"])
            if q in used:continue
            t=encode(r)
            if len(t)>384:continue
            used.add(q);rows.append(dict(source_index=int(i),answer=int(r["answer"]),n_tokens=len(t)))
            if len(rows)==n:break
        assert len(rows)==n,split
        return rows
    x=dict(input_mode="fresh_data_locked",mc=dict(train=sample("auxiliary_train",1024),validation=sample("validation",128)),test=test,masks={},method_notes={},calibration_count=32)
    check(x)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:json.dump(x,f,separators=(",",":"))
    tmp.replace(path)
    print("Exact Fresh400 data verified and saved:",path,flush=True)
if __name__=="__main__":main()
