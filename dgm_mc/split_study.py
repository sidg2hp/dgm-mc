"""Factorial, paired evaluation of split and global controls with fresh streams."""
import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .conditional_split import SplitControl
from .provenance import ROOT,manifest,seed_for,sha256,write_json
from .reveal import Basket,fit


def sobol(d,power,seed):
    u=qmc.Sobol(d,scramble=True,seed=seed%2**32).random_base2(power)
    return ndtri(np.clip(u,1e-15,1-1e-15))


def adjusted(control,a,weights=None,learn=False):
    h,p=control.heads(a)
    y=control.basket.payoff(a)
    if weights is None:
        if learn:
            correction=fit(y-h@control.slopes,np.column_stack([h,p]))
            return np.r_[control.slopes,np.zeros(5)]+correction
        return np.r_[control.slopes,fit(y-h@control.slopes,p)]
    return y-h@weights[:-5]-p@weights[-5:]


def reference(b,key):
    # Independent training and randomized integration. Choose control family on
    # separate validation data only, to keep the reference conditionally unbiased.
    ctrl=SplitControl(b,65)
    rng=np.random.default_rng(seed_for("split_ref_fit",key))
    a=b.amplitudes(rng.standard_normal((8192,len(b.mass))))
    weights=adjusted(ctrl,a)
    beta=fit(b.payoff(a),b.polynomial(a))
    a=b.amplitudes(rng.standard_normal((8192,len(b.mass))))
    use_split=adjusted(ctrl,a,weights).var()<(b.payoff(a)-b.polynomial(a)@beta).var()
    prices=[]
    for i in range(16):
        a=b.amplitudes(sobol(len(b.mass),13,seed_for("split_ref_rqmc",key,i)))
        res=adjusted(ctrl,a,weights) if use_split else b.payoff(a)-b.polynomial(a)@beta
        prices.append(res.mean())
    return dict(price=np.mean(prices),se=np.std(prices,ddof=1)/4,means=prices,
                control="split65" if use_split else "quintic",beta=(weights if use_split else beta).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    cfg=json.loads((ROOT/"configs/split.json").read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.split_study --output "+str(args.output)))
    begin=perf_counter()
    for d in cfg["dimensions"]:
        designs=list(product([0,1],repeat=3)) if d==100 else [(0,0,0),(1,1,1)]
        for design in designs:
            centers=cfg["centers"] if d==100 and len(set(design))==1 else [1]
            for center in centers:
                key=f"{d}_{''.join(map(str,design))}_{center}"
                b=Basket(d,center,"base",design=design)
                base=SplitControl(b,25)
                ctrls={n:SplitControl(b,n) for n in cfg["knots"]}
                ref=reference(b,key)
                rows,weights,times=[],[],[]
                for seed in cfg["pilot_seeds"]:
                    rng=np.random.default_rng(seed_for("split_fit",key,seed))
                    a=b.amplitudes(rng.standard_normal((cfg["pilot_paths"],d)))
                    p=b.polynomial(a)
                    y=b.payoff(a)
                    global_beta=fit(y,p)
                    betas={n:adjusted(c,a) for n,c in ctrls.items()}
                    learned=adjusted(base,a,learn=True)
                    _,bulk_p=base.heads(a)
                    bulk_only=fit(y,bulk_p)
                    weights.append(dict(seed=seed,global_beta=global_beta.tolist(),learned=learned.tolist(),
                                   bulk=bulk_only.tolist(),split={n:v.tolist() for n,v in betas.items()}))
                    for rep in range(cfg["repeats"]):
                        rng=np.random.default_rng(seed_for("split_test",key,seed,rep))
                        a=b.amplitudes(rng.standard_normal((cfg["paths"],d)))
                        y=b.payoff(a)
                        h,p=base.heads(a)
                        vals={"conditional":y,"quintic":y-b.polynomial(a)@global_beta,
                              "lead":y-h@base.slopes,"bulk":y-p@bulk_only,
                              "learned":y-h@learned[:-5]-p@learned[-5:]}
                        vals.update({f"split{n}":adjusted(c,a,betas[n]) for n,c in ctrls.items()})
                        for name,v in vals.items():
                            rows.append(dict(method=name,seed=seed,repeat=rep,price=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v))))
                        means=[]
                        for j in range(8):
                            a=b.amplitudes(sobol(d,6,seed_for("cond_sobol",key,seed,rep,j)))
                            means.append(b.payoff(a).mean())
                        rows.append(dict(method="rqmc",seed=seed,repeat=rep,price=np.mean(means),se=np.std(means,ddof=1)/np.sqrt(8)))
                    if d==100 and center==1 and len(set(design))==1:
                        for rep in range(12):
                            for method in (["split25","quintic"] if rep%2 else ["quintic","split25"]):
                                rng=np.random.default_rng(seed_for("split_time",key,seed,rep))
                                t=perf_counter()
                                a=b.amplitudes(rng.standard_normal((cfg["pilot_paths"],d)))
                                beta=adjusted(base,a) if method=="split25" else fit(b.payoff(a),b.polynomial(a))
                                s=perf_counter()
                                a=b.amplitudes(rng.standard_normal((cfg["paths"],d)))
                                y=adjusted(base,a,beta) if method=="split25" else b.payoff(a)-b.polynomial(a)@beta
                                y.mean()
                                y.std(ddof=1)
                                times.append(dict(method=method,seed=seed,repeat=rep,pilot=s-t,evaluation=perf_counter()-s))
                write_json(args.output/(key+".json"),dict(d=d,center=center,design=design,ref=ref,
                        share=b.variance[0]/b.variance.sum(),rows=rows,weights=weights,times=times))
                print(key,flush=True)
    write_json(args.output/"completion.json",dict(seconds=perf_counter()-begin,
               files={p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()
