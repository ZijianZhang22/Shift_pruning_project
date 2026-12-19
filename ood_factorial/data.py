"""Exact semantic MMLU and OOD sample selections from the original experiment."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

QWEN_SMALL="Qwen/Qwen2.5-1.5B"
SMALL_REV="8faed761d45a263340a0528343f099c05c9a4323"
MMLU_REV="c30699e8356da336a370243923dbaf21066bb9fe"
OOD_REVS={"hellaswag":("Rowan/hellaswag","218ec52e09a7e7462a5400043bb9a69a41d06b76"),
          "piqa":("baber/piqa","142f6d7367fd9877f0fb3b5734ea6a545f54cdd1"),
          "wikitext":("Salesforce/wikitext","b08601e04326c79dfdd32d625aee71d232d685c3")}
CHOICES_SHA="8a28b4bea9158a81b9a8710aa7f8f46f4ca648e4128b073778b595258e2cac6d"
WIKI_SHA="069de3e782d0f61736e593f6d995478fcb9ae8377327ecfa1d57dc10045b3a7c"

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

def read_gz(path):
    with gzip.open(path,"rt") as f:return json.load(f)

def write_gz(path,value):
    p=Path(path);tmp=p.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:json.dump(value,f,separators=(",",":"))
    tmp.replace(p)

def prompt(r,opts):
    return ("The following is a multiple-choice question. Choose the correct answer.\n\n"+
            r["question"]+"\n"+"\n".join(f"{c}. {v}" for c,v in zip("ABCD",opts))+"\nAnswer:")

def fresh_archive(root):
    archive=read_gz(root/"fresh_inputs.json.gz")
    lock=json.loads((root/"fresh_data_lock.json").read_text())
    assert digest(archive["test"])==lock["test_sha256"] and digest(archive["mc"])==lock["mc_sha256"]
    assert len(archive["test"])==600 and len(archive["mc"]["train"])==1024 and len(archive["mc"]["validation"])==128
    return archive

def mmlu_rows(root,tok,small):
    archive=fresh_archive(root)
    result={}
    norm=lambda q:" ".join(q.lower().split())
    testq=set()
    ds=load_dataset("cais/mmlu","all",split="test",revision=MMLU_REV)
    test=[]
    for old in archive["test"]:
        i=int(old["id"].rsplit(":",1)[-1]);r=ds[i]
        assert r["subject"]==old["subject"] and r["question"]==old["question"] and int(r["answer"])==int(old["answer"])
        p=prompt(r,r["choices"]); ids=tok.encode(p,add_special_tokens=False)
        if small:assert ids==old["input_ids"]
        testq.add(norm(r["question"]))
        test.append(dict(id=old["id"],subject=old["subject"],domain=old["domain"],answer=int(old["answer"]),input_ids=ids,prompt=p))
    result["test"]=test
    used=set(testq)
    for key,split in [("train","auxiliary_train"),("validation","validation")]:
        ds=load_dataset("cais/mmlu","all",split=split,revision=MMLU_REV)
        rows=[]
        for old in archive["mc"][key]:
            i=int(old["source_index"]);r=ds[i]
            shift=(int(old["answer"])-int(r["answer"]))%4
            if key!="train":assert shift==0
            opts=list(r["choices"]);opts=opts[-shift:]+opts[:-shift] if shift else opts
            p=prompt(r,opts);ids=tok.encode(p,add_special_tokens=False)
            if small:assert len(ids)==old["n_tokens"]
            q=norm(r["question"]);assert q not in used;used.add(q)
            rows.append(dict(id=f"{split}:{i}",answer=int(old["answer"]),input_ids=ids,prompt=p))
        result[key]=rows
    # Do not silently filter different rows or truncate to match a tokenizer.
    lengths=[len(r["input_ids"]) for k in result for r in result[k]]
    assert max(lengths)<=4096, "Unexpectedly long prompt; review, do not drop rows"
    # For the original model preserve the historical single-letter scoring.
    # New models use tokenizer continuation IDs at exact Answer: boundary.
    first=result["train"][0]
    pref=first["input_ids"]
    if small:
        choice=[tok.encode(" "+c,add_special_tokens=False) for c in "ABCD"]
        assert all(len(i)==1 for i in choice)
        choice=[i[0] for i in choice]
    else:
        choice=[]
        for c in "ABCD":
            seq=tok.encode(first["prompt"]+" "+c,add_special_tokens=False)
            assert seq[:-1]==pref, "Model requires different multi-token answer scoring"
            choice.append(seq[-1])
        assert len(set(choice))==4
        for rows in result.values():
            for r in rows:
                for c,idx in zip("ABCD",choice):
                    assert tok.encode(r["prompt"]+" "+c,add_special_tokens=False)==r["input_ids"]+[idx], "Nonuniform answer boundary; review tokenizer"
    for rows in result.values():
        for r in rows:r.pop("prompt")
    result["choice_ids"]=choice
    result["source_semantic_sha"]={"test":digest(archive["test"]),"mc":digest(archive["mc"])}
    return result

def ood_rows(tok,small,E):
    choices={}
    for task,limit,seed in [("hellaswag",1000,42),("piqa",0,43)]:
        repo,rev=OOD_REVS[task]
        ds=load_dataset(repo,split="validation",revision=rev)
        rows=[]
        for i in E.fixed_indices(len(ds),limit,seed):
            r=ds[i]
            if task=="hellaswag":
                p=E.clean_hellaswag(r["activity_label"]+": "+r["ctx_a"]+" "+r["ctx_b"].capitalize())
                opts=[E.clean_hellaswag(x) for x in r["endings"]]
            else:
                p=f"Question: {r['goal']}\nAnswer:";opts=[r["sol1"],r["sol2"]]
            rows.append(dict(id=f"{task}:{i}",prompt=p,options=opts,gold=int(r["label"])))
        choices[task]=rows
    assert digest(choices)==CHOICES_SHA, "HellaSwag/PIQA original semantic samples changed"
    repo,rev=OOD_REVS["wikitext"]
    ds=load_dataset(repo,"wikitext-2-raw-v1",split="test",revision=rev)
    text="\n\n".join(ds["text"])
    old_tok=tok if small else AutoTokenizer.from_pretrained(QWEN_SMALL,revision=SMALL_REV)
    old_ids=old_tok.encode(text,add_special_tokens=False)
    assert digest(old_ids)==WIKI_SHA, "WikiText original corpus tokenization changed"
    ids=old_ids if small else tok.encode(text,add_special_tokens=False)
    probes={}
    for j,task in enumerate(("hellaswag","piqa")):
        probes[task]=[dict(id=choices[task][i]["id"],input_ids=tok.encode(
            choices[task][i]["prompt"],add_special_tokens=False))
            for i in E.fixed_indices(len(choices[task]),256,52+j)]
    ends=np.linspace(2,len(old_ids),256,dtype=int)
    probes["wikitext"]=[]
    for end in ends:
        chunk=old_ids[max(0,int(end)-128):int(end)]
        seq=chunk if small else tok.encode(old_tok.decode(chunk,skip_special_tokens=False,
                        clean_up_tokenization_spaces=False),add_special_tokens=False)
        assert seq
        probes["wikitext"].append(dict(id=f"wiki_end:{end}",input_ids=seq))
    return dict(choices=choices,wiki_ids=ids,probes=probes,wiki_bytes=len(text.encode("utf-8")),
                choices_sha=CHOICES_SHA,original_wiki_digest=WIKI_SHA,
                revisions=OOD_REVS,protocol="same semantic locked OOD; native model tokenizer")
