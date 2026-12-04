"""Bias/cost comparison against integration of the leading lognormal shock."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_hermitenorm

from .certified import QuantizedSplit
from .provenance import manifest,seed_for,write_json,sha256
from .reveal import Basket,STRIKE,call,fit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=dict(d=100,designs=["base","concentrated"],pilot=2048,paths=1024,
             seeds=[11,29,47],repeats=24,orders=[16,64,256])
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.quadrature_study --output "+str(args.output)))
    start=perf_counter()
    for market in cfg["designs"]:
        b=Basket(100,1,market)
        net=QuantizedSplit(b,65)
        rules={}
        for order in cfg["orders"]:
            x,w=roots_hermitenorm(order)
            rules[str(order)]=(b.mass[0]*np.exp(b.vol[0]*x-.5*b.vol[0]**2),w/np.sqrt(2*np.pi))
        def values(bulk,method):
            if method=="lower":
                return call(b.mass[0],net.knots-bulk[:,None],b.vol[0])@net.slopes[1:]
            nodes,weights=rules[method]
            return call(bulk[:,None]+nodes,STRIKE,b.common)@weights
        def sample(n,seed):
            rng=np.random.default_rng(seed)
            a=b.mass[1:]*np.exp(b.vol[1:]*rng.standard_normal((n,99))-.5*b.vol[1:]**2)
            bulk=a.sum(axis=1)
            z=(bulk-net.bulk_mean)/net.bulk_sd
            return bulk,np.column_stack([z**j-net.bulk_moments[j-1] for j in range(1,6)])
        # Independent conditional-price audit on fixed empirical outer quantiles.
        bulk,_=sample(8192,seed_for("quad_nodes",market))
        grid=np.quantile(bulk,np.linspace(0,1,41))
        exact=np.array([quad(lambda z:call(v+b.mass[0]*np.exp(b.vol[0]*z-.5*b.vol[0]**2),STRIKE,b.common)
                             *np.exp(-z*z/2)/np.sqrt(2*np.pi),-12,12,epsabs=2e-13,epsrel=2e-13)[0] for v in grid])
        methods=["16","64","256","lower"]
        audit={method:(values(grid,method)-exact).tolist() for method in methods}
        rows=[]
        for s in cfg["seeds"]:
            bulk,p=sample(2048,seed_for("quad_train",market,s))
            weights={method:fit(values(bulk,method),p) for method in methods}
            for rep in range(cfg["repeats"]):
                for i in range(len(methods)):
                    method=methods[(i+rep)%len(methods)]
                    t=perf_counter()
                    bulk,p=sample(1024,seed_for("quad_test",market,s,rep))
                    y=values(bulk,method)-p@weights[method]
                    price=y.mean()
                    se=y.std(ddof=1)/32
                    rows.append(dict(seed=s,repeat=rep,method=method,price=price,se=se,seconds=perf_counter()-t))
        write_json(args.output/(market+".json"),dict(market=market,grid=grid.tolist(),
                   integrated=exact.tolist(),conditional_errors=audit,rows=rows))
    write_json(args.output/"completion.json",dict(seconds=perf_counter()-start,
               files={p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()
