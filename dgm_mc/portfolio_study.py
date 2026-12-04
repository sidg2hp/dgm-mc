"""Out-of-design comparison with stratified integration of the dominant asset."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from .certified import QuantizedSplit
from .provenance import manifest,seed_for,sha256,write_json
from .reveal import Basket,STRIKE,call,fit
from .split_study import adjusted,reference


def portfolio(d,large):
    # The two dimensions use the same design law, never a training portfolio.
    rng=np.random.default_rng(seed_for("portfolio",d))
    spots=np.exp(rng.uniform(-.22,.22,d))
    vol=rng.uniform(.23,.60,d)
    w=rng.uniform(.5,1.5,d)
    w=w/w.sum()
    if large:
        w[large:]*=.5/w[large:].sum()
        w[:large]=.5/large
    return Basket.from_factors(spots,w,vol,.055)


def units(b,net,rng,n,method):
    z=rng.standard_normal((n,len(b.mass)))
    a=b.amplitudes(z)
    if method=="polynomial":
        return b.payoff(a),b.polynomial(a)
    if method=="cert65":
        h,p=net.heads(a)
        return b.payoff(a)-h@net.slopes,p
    q=int(method.removeprefix("strat"))
    bulk=a[:,1:].sum(axis=1)
    u=(np.arange(q)+rng.random((n,q)))/q
    lead=b.mass[0]*np.exp(b.vol[0]*ndtri(np.maximum(u,1e-300))-.5*b.vol[0]**2)
    y=call(bulk[:,None]+lead,STRIKE,b.common).mean(axis=1)
    standard=(bulk-net.bulk_mean)/net.bulk_sd
    p=np.column_stack([standard**j-net.bulk_moments[j-1] for j in range(1,6)])
    return y,p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=dict(dimensions=[64,256],large=[0,1,2],pilot=2048,evaluation=1024,
             seeds=[11,29,47],repeats=24,methods=["cert65","strat32","strat128","polynomial"])
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.portfolio_study --output "+str(args.output)))
    start=perf_counter()
    for d in cfg["dimensions"]:
        for large in cfg["large"]:
            b=portfolio(d,large)
            key=f"{d}_{large}"
            net=QuantizedSplit(b,65)
            ref=reference(b,"portfolio"+key)
            rows,models=[],[]
            for s in cfg["seeds"]:
                weights={}
                for method in cfg["methods"]:
                    rng=np.random.default_rng(seed_for("portfolio_fit",key,s))
                    begin=perf_counter()
                    y,p=units(b,net,rng,cfg["pilot"],method)
                    weights[method]=fit(y,p)
                    models.append(dict(seed=s,method=method,beta=weights[method].tolist(),seconds=perf_counter()-begin))
                for rep in range(cfg["repeats"]):
                    for i in range(4):
                        method=cfg["methods"][(rep+i)%4]
                        rng=np.random.default_rng(seed_for("portfolio_test",key,s,rep))
                        begin=perf_counter()
                        y,p=units(b,net,rng,cfg["evaluation"],method)
                        residual=y-p@weights[method]
                        price=residual.mean()
                        se=residual.std(ddof=1)/np.sqrt(len(y))
                        rows.append(dict(method=method,seed=s,repeat=rep,price=price,se=se,seconds=perf_counter()-begin))
            write_json(args.output/(key+".json"),dict(d=d,large=large,ref=ref,share=b.variance[0]/b.variance.sum(),
                       vol=b.vol.tolist(),weights=b.weights.tolist(),spots=b.spots.tolist(),models=models,rows=rows))
            print(key,flush=True)
    write_json(args.output/"completion.json",dict(seconds=perf_counter()-start,
               files={p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()
