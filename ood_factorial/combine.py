"""Merge complete or partial factorial results and plot absolute / gain grids."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRUNERS=["repo_group_matched","gate_taylor","sap_mse","sap_pca","sap_fisher"]
SHORT=["Group Taylor","Gate Taylor","SAP-MSE","SAP-PCA","SAP-Fisher"]
KINDS=["pruned","base","mse","pca","fisher"]
NAMES=["Pruned","Std FT","MSE FT","PCA FT","Fisher FT"]
METRICS=[("mmlu_accuracy_pct","MMLU (%)"),
         ("hellaswag_accuracy_norm_pct","HellaSwag normalized (%)"),
         ("piqa_accuracy_norm_pct","PIQA normalized (%)"),
         ("wikitext_perplexity","WikiText PPL")]
def plot(df,path,delta=False):
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,(metric,label) in zip(axs.flat,METRICS):
        m=df.pivot(index="pruner",columns="recovery",values=metric).reindex(index=PRUNERS,columns=KINDS)
        if delta:
            m=(m.rsub(m.pruned,axis=0).div(m.pruned,axis=0)*100 if metric.endswith("perplexity")
               else m.sub(m.pruned,axis=0))
            m=m.drop(columns="pruned")
        v=m.to_numpy(dtype=float);ppl=metric.endswith("perplexity")
        if delta:
            vmax=max(np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1.,1e-5)
            im=ax.imshow(v,cmap="RdYlGn",vmin=-vmax,vmax=vmax)
        else:im=ax.imshow(v,cmap="viridis_r" if ppl else "viridis")
        ax.set_yticks(range(5),SHORT);ax.set_xticks(range(len(m.columns)),NAMES[1:] if delta else NAMES,rotation=15)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j,i,(f"{v[i,j]:+.2f}" if delta else f"{v[i,j]:.2f}") if np.isfinite(v[i,j]) else "—",
                        ha="center",va="center",fontsize=9,color="black",
                        bbox=dict(facecolor="white",alpha=.7,edgecolor="none",pad=1.5))
        dense=df.loc[df.pruner=="dense",metric]
        title=(label+" — improvement vs Pruned" if delta else label+(f" (Dense {dense.iloc[0]:.2f})" if len(dense) else ""))
        if delta:title+=" (% decrease)" if ppl else " (pp)"
        ax.set_title(title,fontsize=11);fig.colorbar(im,ax=ax,fraction=.045)
    fig.suptitle(str(df.model.iloc[0])+" | "+("Recovery gains" if delta else "Absolute performance"))
    fig.savefig(path,dpi=170);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data=[]
    for i,folder in enumerate(a.runs):
        d=pd.read_csv(folder/"comparison.csv");d["run"]=str(folder);data.append(d)
        plot(d,a.out/f"{i}_{folder.name}_absolute.png")
        plot(d,a.out/f"{i}_{folder.name}_gain.png",True)
    df=pd.concat(data,ignore_index=True);df.to_csv(a.out/"combined_comparison.csv",index=False)
    rows=[]
    for (run,model,pruner),g in df.groupby(["run","model","pruner"]):
        b=g[g.recovery=="pruned"]
        if len(b)!=1:continue
        b=b.iloc[0]
        for _,r in g[g.recovery!="pruned"].iterrows():
            q=dict(run=run,model=model,pruner=pruner,recovery=r.recovery)
            for k,_ in METRICS:
                q[k+"_gain"]=(100*(1-r[k]/b[k]) if k.endswith("perplexity") else r[k]-b[k])
            rows.append(q)
    pd.DataFrame(rows).to_csv(a.out/"effect_vs_pruned.csv",index=False)
if __name__=="__main__":main()
