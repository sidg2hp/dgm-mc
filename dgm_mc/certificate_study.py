"""Fresh evaluation of certified heads and an independent validation selector."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .certified import QuantizedSplit,classical
from .provenance import manifest,seed_for,sha256,write_json
from .reveal import Basket,fit
from .split_study import adjusted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-run",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    cfg=dict(train=2048,validation=4096,evaluation=1024,repeats=24,seeds=[11,29,47],widths=[9,25,65])
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.certificate_study --split-run "+str(args.split_run)+" --output "+str(args.output)))
    completion=json.loads((args.split_run/"completion.json").read_text())
    for name,digest in completion["files"].items():
        path=args.split_run/name
        if sha256(path)!=digest:
            raise ValueError("Input digest mismatch")
        if name=="manifest.json":
            continue
        old=json.loads(path.read_text())
        d=old["d"]
        b=Basket(d,old["center"],"base",design=old["design"])
        nets={n:QuantizedSplit(b,n) for n in cfg["widths"]}
        rows,models,timing=[],[],[]
        for seed in cfg["seeds"]:
            def draw(role,count,repeat=0):
                rng=np.random.default_rng(seed_for("cert",name,role,seed,repeat))
                z=rng.standard_normal((count,d))
                return z,b.amplitudes(z)
            z,a=draw("fit",cfg["train"])
            poly=b.polynomial(a)
            y=b.payoff(a)
            polys={n:fit(y,poly[:,:n]) for n in range(1,6)}
            betas={n:adjusted(net,a) for n,net in nets.items()}
            # Geometric exercise event, single-call upper bound, and moments 1,2.
            x=np.column_stack([classical(b,z,a),poly[:,:2]])
            classical_beta=fit(y,x)
            z,a=draw("validation",cfg["validation"])
            p=b.polynomial(a)
            y=b.payoff(a)
            best_degree=min(polys,key=lambda n:np.var(y-p[:,:n]@polys[n]))
            vp=np.var(y-p[:,:best_degree]@polys[best_degree])
            vs=np.var(adjusted(nets[65],a,betas[65]))
            select_split=bool(vs<vp)
            models.append(dict(seed=seed,degree=best_degree,split=select_split,
                         poly={n:v.tolist() for n,v in polys.items()},classical=classical_beta.tolist(),
                         weights={n:v.tolist() for n,v in betas.items()}))
            for rep in range(cfg["repeats"]):
                z,a=draw("test",cfg["evaluation"],rep)
                y=b.payoff(a)
                p=b.polynomial(a)
                x=np.column_stack([classical(b,z,a),p[:,:2]])
                vals={"classical":y-x@classical_beta,"polynomial":y-p[:,:best_degree]@polys[best_degree]}
                vals.update({f"cert{n}":adjusted(net,a,betas[n]) for n,net in nets.items()})
                vals["selected"]=vals["cert65"] if select_split else vals["polynomial"]
                for method,val in vals.items():
                    rows.append(dict(seed=seed,repeat=rep,method=method,price=val.mean(),se=val.std(ddof=1)/np.sqrt(len(val))))
                if d==100 and old["center"]==1 and len(set(old["design"]))==1:
                    methods=["cert65","polynomial","classical"]
                    for i in range(3):
                        method=methods[(rep+i)%3]
                        t=perf_counter()
                        zz,aa=draw("timing",1024,rep)
                        if method=="cert65":
                            residual=adjusted(nets[65],aa,betas[65])
                        elif method=="polynomial":
                            residual=b.payoff(aa)-b.polynomial(aa)[:,:best_degree]@polys[best_degree]
                        else:
                            features=np.column_stack([classical(b,zz,aa),b.polynomial(aa)[:,:2]])
                            residual=b.payoff(aa)-features@classical_beta
                        residual.mean()
                        residual.std(ddof=1)
                        timing.append(dict(seed=seed,repeat=rep,method=method,seconds=perf_counter()-t))
        write_json(args.output/name,dict(d=d,design=old["design"],center=old["center"],ref=old["ref"],
                   source_sha256=digest,delta={n:c.delta for n,c in nets.items()},rows=rows,timing=timing,models=models))
        print(name,flush=True)
    write_json(args.output/"completion.json",dict(seconds=perf_counter()-start,
               files={p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()
