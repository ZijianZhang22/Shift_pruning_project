"""Focused 2x2 OOD experiment: GroupTaylor vs SAP-Fisher, FT vs Fisher FT.

Qwen2.5-1.5B: reuse the completed historical dense and GroupTaylor result
rows and archived SAP-Fisher mask. Evaluate only SAP-Fisher states.
Qwen3-8B-Base: evaluate dense, both pruners, and both recovery objectives.
Run in a NEW output directory. Existing factorial entry point stays unchanged.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import run as F

# Exact rows exported by ood_fisher_run/ood/comparison.csv.
# Original archive: ood_fisher_analysis.tar.gz. Do not treat historical rows
# as newly evaluated or compute paired significance from aggregate values.
HISTORICAL = """arm,mmlu_accuracy_pct,mmlu_nmse,mmlu_one_minus_cka,mmlu_mmd2_biased,mmlu_principal_angle_distance,mmlu_output_kl,mmlu_choice_fisher_shift,hellaswag_accuracy_pct,hellaswag_accuracy_norm_pct,piqa_accuracy_pct,piqa_accuracy_norm_pct,wikitext_perplexity,wikitext_nll_per_token,hellaswag_nmse,hellaswag_one_minus_cka,hellaswag_mmd2_biased,hellaswag_principal_angle_distance,hellaswag_output_kl,piqa_nmse,piqa_one_minus_cka,piqa_mmd2_biased,piqa_principal_angle_distance,piqa_output_kl,wikitext_nmse,wikitext_one_minus_cka,wikitext_mmd2_biased,wikitext_principal_angle_distance,wikitext_output_kl
dense,58.833333333333336,0.0,-6.411756787981306e-06,0.0,0.0003784003991833223,-4.01622765170634e-10,0.0,51.6,69.0,75.62568008705114,75.89771490750816,8.84456670754199,2.1798033391356304,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
pruned,47.833333333333336,0.04782387973474605,0.04719160497188568,0.19731880937303817,0.5000626806701932,0.27350659352106355,0.05231690010987222,42.6,56.699999999999996,68.11751904243744,67.51904243743199,17.77243076660576,2.8776484232790005,0.07618985045701265,0.007925480604171753,0.017057842441967556,0.4758333968264716,0.40956827424815856,0.10925585736653634,0.09212175224508558,0.24390659374850138,0.6403512241584914,0.6024343819008209,0.14999681524932384,0.05625214959893908,0.010543420910835266,0.4659194201231003,0.8173130698232853
standard_ft,53.166666666666664,0.1291526626529438,0.1466574626309531,0.5011694559029171,0.6183680019208363,1.0187134080131848,0.1441635750234127,42.699999999999996,57.099999999999994,68.55277475516867,68.33514689880305,17.55156239031903,2.86514297103878,0.07855869995962296,0.008257787142481123,0.018159144691058567,0.4812250403421266,0.40634946298087016,0.12493525166064501,0.09099303185939789,0.3108030568276133,0.6638406930225236,0.6492104604258202,0.1519199081563524,0.05681669073445456,0.010768109134265355,0.4693923773510115,0.8190687308147062
fisher_ft,54.166666666666664,0.0662530236877501,0.08375432874475207,0.28399896941014696,0.5450524272663253,0.4925039795413613,0.07282867934554815,42.8,57.4,68.60718171926007,68.00870511425462,17.622469019460574,2.869174736653883,0.07635193750528353,0.008055763585226876,0.017327813165528432,0.4780547831739698,0.40673075083759613,0.10705128491723112,0.08563295645373208,0.25445717040981564,0.6393026539257595,0.5992673563305289,0.15093011395739658,0.05655600769179208,0.010755730526787894,0.46779470465012957,0.8206288706533087
"""
HISTORICAL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
HISTORICAL_MASK = "dcc25e9c94b15cf9df6405675b39352541194b87a4c63e8e43439959699e7219"
HISTORICAL_MANIFEST = "634072d5b7be9e409904dbbecb047d6f886248088c0d4b3eae1104d1467e9be5"
ORIGINAL_EVAL = F.eval_arm

def focused_masks(a, rows):
    selected = set(a.pruners)
    p = a.out / "masks.json.gz"
    if p.exists():
        saved = F.read_gz(p)
        masks = saved["masks"]
        assert set(masks) == selected, "Use a dedicated focused output directory"
        assert saved["model"] == a.model_id and saved["revision"] == a.revision and saved["keep"] == a.keep
        assert saved["hashes"] == {k:F.digest(v) for k,v in masks.items()}
        for v in masks.values():
            F.validate(v,a.layers,a.width,a.keep)
        return masks
    F.seed(42)
    archive = F.fresh_archive(F.ROOT)
    if a.small:
        assert a.revision == HISTORICAL_REVISION and a.keep == 7168
        assert selected == {"sap_fisher"}
        masks = {"sap_fisher": archive["masks"]["sap_fisher"]}
        print("Reuse archived Fresh400 SAP-Fisher mask; skip historical GroupTaylor calibration", flush=True)
    else:
        assert selected == {"repo_group_matched","sap_fisher"}
        m = F.model(a)
        choice = torch.tensor(rows["choice_ids"], device="cuda")
        # The original shared scorer produces all rank-fusion scores from one
        # pass, but only SAP-Fisher's mask is retained/evaluated.
        masks = {"sap_fisher": F.rank_fusion(m, rows["train"], choice, a.keep, F.R)["sap_fisher"]}
        F.clear()
        masks["repo_group_matched"] = F.group_taylor(m, rows["train"],choice,a.keep,a.group_chunk,F.R)
        del m
        F.clear()
    for v in masks.values():
        F.validate(v,a.layers,a.width,a.keep)
    hashes = {k:F.digest(v) for k,v in masks.items()}
    assert len(set(hashes.values())) == len(hashes)
    F.write_gz(p,dict(masks=masks,hashes=hashes,model=a.model_id,revision=a.revision,keep=a.keep,
                     calibration_ids=[r["id"] for r in rows["train"][:32]]))
    print("Locked focused masks", hashes, flush=True)
    return masks

def focused_eval(a, tok, m, rows, ood, teacher, refs, folder, arm):
    if a.small and arm == "dense":
        # F.evaluation has already collected teacher probe references.
        # No duplicate dense full-benchmark scoring is needed.
        print("Skip full dense evaluation: use archived results; dense reference probes are still required", flush=True)
        return
    return ORIGINAL_EVAL(a,tok,m,rows,ood,teacher,refs,folder,arm)

def merge_historical(out):
    config = json.loads((out/"config.json").read_text())
    assert config["model"] == F.MODELS["qwen15"]
    assert config["revision"] == HISTORICAL_REVISION
    assert config["keep"] == 7168 and config["steps"] == 400 and config["seed"] == 42
    assert config["context"] == 1024 and config["stride"] == 512
    old = pd.read_csv(io.StringIO(HISTORICAL))
    key = {"dense":("dense","none","dense"),"pruned":("repo_group_matched","pruned","repo_group_matched/pruned"),
           "standard_ft":("repo_group_matched","base","repo_group_matched/base"),
           "fisher_ft":("repo_group_matched","fisher","repo_group_matched/fisher")}
    old[["pruner","recovery","arm"]] = pd.DataFrame([key[x] for x in old.arm],index=old.index)
    old["model"] = config["model"]
    old["params_retained_ffn"] = old.pruner.map(lambda k:8960 if k=="dense" else 7168)
    old["ffn_prune_ratio"] = old.pruner.map(lambda k:0. if k=="dense" else .2)
    old["result_source"] = "historical_ood_fisher_analysis"
    old["mask_sha256_legacy"] = old.pruner.map(lambda k:"" if k=="dense" else HISTORICAL_MASK)
    new = pd.read_csv(out/"comparison.csv")
    assert set(new.pruner) == {"sap_fisher"}
    assert set(new.recovery).issubset({"pruned","base","fisher"})
    new["result_source"] = "focused_new_eval"
    merged = pd.concat([old,new],ignore_index=True,sort=False)
    merged.to_csv(out/"comparison_with_historical.csv",index=False)
    F.E.write_json(out/"historical_baseline_provenance.json",dict(
        source_archive="ood_fisher_analysis.tar.gz",
        source_path="ood_fisher_run/ood/comparison.csv",
        model_revision=HISTORICAL_REVISION,mask_sha256=HISTORICAL_MASK,
        original_ood_manifest_sha256=HISTORICAL_MANIFEST,
        historical_rows=["dense","repo_group_matched/pruned","repo_group_matched/base","repo_group_matched/fisher"],
        note="Historical aggregate rows only; cross-mask paired significance needs original question/window data. New SAP-Fisher arms may be retrained on this Pod. No old result was re-evaluated."))
    print("Merged historical baseline and new SAP-Fisher results",out/"comparison_with_historical.csv",flush=True)

def main():
    # Keep all original resume and --reuse handling, but explicitly constrain
    # the experimental design and ensure default 400 steps/20% pruning.
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model",required=True,choices=["qwen15","qwen8"])
    parser.add_argument("--out",required=True,type=Path)
    args,rest=parser.parse_known_args()
    banned=("--pruners","--recoveries","--steps","--ratio","--align","--seed","--revision")
    if any(x==b or x.startswith(b+"=") for x in rest for b in banned):
        parser.error("Focused design fixes the pruners, recoveries, seed, steps, ratio, alignment, and model revision policy")
    if args.model=="qwen15":
        selected=["sap_fisher"]
    else:
        selected=["repo_group_matched","sap_fisher"]
    F.prepare_masks=focused_masks
    F.eval_arm=focused_eval
    sys.argv=[sys.argv[0],"--model",args.model,"--out",str(args.out),"--pruners",*selected,
              "--recoveries","base","fisher",*rest]
    F.main()
    out=args.out.resolve()
    if args.model=="qwen15" and (out/"comparison.csv").exists():
        merge_historical(out)

if __name__=="__main__":
    main()
