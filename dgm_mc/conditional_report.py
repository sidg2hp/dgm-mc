"""Produce the conditional-control paper's tables, figures and source receipts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .provenance import ROOT,sha256,write_json
from .high_dim_report import table
from .certified import QuantizedSplit
from .reveal import Basket,STRIKE,call


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def summary(data,method,ref):
    rows=[r for r in data["rows"] if r["method"]==method]
    return rms([r["se"] for r in rows]),rms([r["price"]-ref for r in rows])


def ratio_interval(data,left,right):
    def array(method):
        rows=sorted((r for r in data["rows"] if r["method"]==method),key=lambda r:(r["seed"],r["repeat"]))
        return np.array([r["se"]**2 for r in rows]).reshape(3,-1)
    left,right=array(left),array(right)
    idx=np.random.default_rng(3409).integers(left.shape[1],size=(4000,*left.shape))
    seeds=np.arange(3)[None,:,None]
    ratios=np.sqrt(left[seeds,idx].mean(axis=(1,2))/right[seeds,idx].mean(axis=(1,2)))
    return np.quantile(ratios,[.025,.975])


def main():
    out=ROOT/"paper/generated"
    datasets={}
    lineage={}
    details=[]
    for study in ["reveal","split","certificate","portfolios","quadrature"]:
        folder=ROOT/"results"/study
        receipt=json.loads((folder/"completion.json").read_text())
        lineage[study]=sha256(folder/"completion.json")
        data={}
        for name,expected in receipt["files"].items():
            if sha256(folder/name)!=expected:
                raise ValueError(f"Integrity failure in {study}/{name}")
            if name=="manifest.json":
                continue
            value=json.loads((folder/name).read_text())
            data[Path(name).stem]=value
            if study=="certificate" and value["source_sha256"]!=sha256(ROOT/"results/split"/name):
                raise ValueError("Reference lineage differs")
            if study=="quadrature":
                key="100_"+("000" if value["market"]=="base" else "111")+"_1"
                ref=datasets["split"][key]["ref"]
            else:
                ref=value.get("ref",value.get("reference"))
            for method in sorted({r["method"] for r in value["rows"]}):
                se,rmse=summary(value,method,ref["price"])
                details.append(dict(study=study,case=name,method=method,rms_se=se,rmse=rmse,
                                    reference=ref["price"],reference_se=ref["se"]))
        datasets[study]=data
    with (out/"conditional_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=details[0]);w.writeheader();w.writerows(details)
    write_json(out/"conditional_lineage.json",lineage)
    cert=datasets["certificate"]
    rows=[]
    for key,v in sorted(cert.items()):
        if v["d"]!=100 or v["center"]!=1:
            continue
        vals=[summary(v,m,v["ref"]["price"])[0] for m in ["classical","polynomial","cert65"]]
        lo,hi=ratio_interval(v,"polynomial","cert65")
        rows.append(["".join(map(str,v["design"])),f"{datasets['split'][key]['share']:.2f}",
                     *[f"{x:.2g}" for x in vals],f"{vals[1]/vals[2]:.2g}",
                     f"[{lo:.2g}, {hi:.2g}]",sum(m["split"] for m in v["models"])])
    table(out/"conditional_factorial.tex",["Design","Share","Classical","Poly.","Split","Ratio","95\\% interval","Picks"],rows)
    rows=[]
    for key,v in sorted(datasets["portfolios"].items(),key=lambda x:(x[1]["d"],x[1]["large"])):
        rows.append([v["d"],v["large"],f"{v['share']:.2f}"]+
                    [f"{summary(v,m,v['ref']['price'])[1]:.2g}" for m in ["polynomial","strat32","strat128","cert65"]]+
                    [f"{1000*np.median([r['seconds'] for r in v['rows'] if r['method']==m]):.1f}" for m in ["strat128","cert65"]])
    table(out/"conditional_portfolios.tex",["$d$","Large","Share","Poly.","Strat32","Strat128","Split","Strat ms","Split ms"],rows)
    rows=[]
    for key,v in datasets["quadrature"].items():
        ref=cert["100_"+("000" if key=="base" else "111")+"_1"]["ref"]["price"]
        for method in ["16","64","256","lower"]:
            se,rmse=summary(v,method,ref)
            rows.append([key,method,f"{np.max(np.abs(v['conditional_errors'][method])):.2g}",f"{se:.2g}",f"{rmse:.2g}",
                         f"{1000*np.median([r['seconds'] for r in v['rows'] if r['method']==method]):.1f}"])
    table(out/"conditional_quadrature.tex",["Basket","Rule","Grid max error","RMS SE","RMSE","Eval. ms"],rows)
    rows=[]
    for key,v in sorted(cert.items(),key=lambda item:(item[1]["d"],item[1]["design"],item[1]["center"])):
        if len(set(v["design"]))>1:
            continue
        split=datasets["split"][key]
        rows.append([v["d"],"diffuse" if v["design"][0]==0 else "stress",v["center"],
                     *[f"{summary(split,m,v['ref']['price'])[0]:.2g}" for m in ["bulk","lead","learned","split25"]],
                     *[f"{summary(v,m,v['ref']['price'])[0]:.2g}" for m in ["cert9","cert25","cert65"]]])
    table(out/"conditional_ablations.tex",["$d$","Market","Spot","Bulk","Lead","Free","Secant","Q9","Q25","Q65"],rows)
    rows=[]
    for key,v in sorted(datasets["reveal"].items(),key=lambda i:(i[1]["d"],i[1]["market"])):
        if v["center"]==1:
            rows.append([v["d"],v["market"]]+[f"{summary(v,m,v['reference']['price'])[0]:.2g}" for m in
                          ["raw_geo","conditional","cubic","quintic","shared","reveal","reverse"]])
    table(out/"conditional_reveal.tex",["$d$","Market","Geo.","Cond.","Cubic","Quintic","Tied","Mod.","Rev."],rows)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.55))
    for name,color in [("000","#18648a"),("111","#a64c24")]:
        values=[]
        for d in [5,25,100]:
            v=cert[f"{d}_{name}_1"]
            values.append([summary(v,m,v["ref"]["price"])[0] for m in ["polynomial","cert65"]])
        a=np.array(values)
        label="Diffuse" if name=="000" else "Stress"
        axes[0].plot([5,25,100],a[:,0]/a[:,1],marker="o",label=label,color=color)
    axes[0].axhline(1,lw=.9,ls="--",color=".45");axes[0].set(yscale="log",xticks=[5,25,100],xlabel="Assets",ylabel="Polynomial / split RMS SE")
    axes[0].legend(fontsize=8)
    b=Basket(100,1,"concentrated")
    grid=np.linspace(.87,1.04,1500)
    for width in [9,25,65]:
        net=QuantizedSplit(b,width)
        gap=call(grid,STRIKE,b.common)-np.maximum(grid[:,None]-net.knots,0)@net.slopes[1:]
        line,=axes[1].plot(grid,1e6*gap,label=f"{width} cells",lw=1)
        axes[1].axhline(1e6*net.delta,color=line.get_color(),lw=.7,ls=":")
    axes[1].set(xlabel="Basket amplitude",ylabel="Jensen gap ($10^{-6}$)")
    axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"conditional_regimes.pdf",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,2.05))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,label,color):
        ax.text(x,y,label,va="center",ha="center",fontsize=9,bbox=dict(boxstyle="round,pad=.45",fc=color,ec="#63737a"))
    def arrow(x,y,u,v):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="->",lw=1,color="#394f58"))
    box(.15,.53,"Common shock\nintegrated analytically","#e7eff7")
    box(.51,.78,"Largest asset + bulk\ncenter each strike hinge","#e4efe8")
    box(.51,.25,"Remaining assets\ncenter five bulk moments","#f3ebdd")
    box(.86,.53,"Fresh residuals\nmean and SE","#e7eff7")
    for y in [.78,.25]:
        arrow(.29,.53,.365,y);arrow(.65,y,.765,.53)
    fig.tight_layout();fig.savefig(out/"conditional_architecture.pdf",bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    main()
