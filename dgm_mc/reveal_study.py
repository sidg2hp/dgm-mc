"""Run the predeclared asset-reveal study on CPU with one BLAS thread."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .provenance import ROOT, manifest, seed_for, sha256, write_json
from .reveal import Basket, STRIKE, call, fit


def features(b,z):
    a = b.amplitudes(z)
    h = b.reveal(a)
    k = 1+len(b.knots)
    p = b.polynomial(a)
    return b.payoff(a), {
        "conditional": p[:,:0], "geometric": b.geometric(z)[:,None],
        "linear": p[:,:1], "cubic": p[:,:3], "quintic": p,
        "interpolation": h[:,:k], "shared": h[:,:k], "reveal": h,
        "reverse": b.reveal(a,reverse=True), "hybrid": np.column_stack([p,h])}


def reference(b,cfg,key):
    # Subtract a deterministic Taylor control. Each scramble still targets
    # the original price. The pilot and evaluation paths are disjoint.
    m,s,v = b.mean,b.sd,b.common
    from scipy.special import ndtr
    d1 = np.log(m/STRIKE)/v+v/2
    beta = np.array([ndtr(d1)*s,np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)*s*s/(2*m*v)])
    prices = []
    for i in range(cfg["reference_scrambles"]):
        engine = qmc.Sobol(len(b.mass),scramble=True,seed=seed_for("ref",key,i)%2**32)
        u = engine.random_base2(cfg["reference_power"])
        a = b.amplitudes(ndtri(np.clip(u,1e-15,1-1e-15)))
        prices.append(float(np.mean(b.payoff(a)-b.polynomial(a)[:,:2]@beta)))
    return dict(price=np.mean(prices),se=np.std(prices,ddof=1)/np.sqrt(len(prices)),scrambles=prices)


def raw_payoffs(b,z,rng):
    common = np.exp(b.common*rng.standard_normal(len(z))-.5*b.common**2)
    a = b.amplitudes(z)
    y = np.maximum(common*a.sum(axis=1)-STRIKE,0)
    g = np.exp((np.log(b.spots)-.5*b.vol**2+z*b.vol)@b.weights)
    total_var = b.common**2+np.sum((b.weights*b.vol)**2)
    mean = np.exp(b.weights@(np.log(b.spots)-.5*b.vol**2)+.5*(total_var-b.common**2))
    return y, np.maximum(common*g-STRIKE,0)-call(mean,STRIKE,np.sqrt(total_var))


def timed(b,method,rng,n,coef):
    start=perf_counter()
    z=rng.standard_normal((n,len(b.mass)))
    a=b.amplitudes(z)
    y=b.payoff(a)
    if method=="hybrid":
        x=np.column_stack([b.polynomial(a),b.reveal(a)])
    elif method=="quintic":
        x=b.polynomial(a)
    elif method=="reveal":
        x=b.reveal(a)
    else:
        raise ValueError(method)
    if coef is None:
        coef=fit(y,x)
    else:
        y=y-x@coef
        y.mean()
        y.std(ddof=1)
    return coef,perf_counter()-start


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    cfg=json.loads((ROOT/"configs/reveal.json").read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.reveal_study --output "+str(args.output)))
    start=perf_counter()
    for market in cfg["markets"]:
        for d in cfg["dimensions"]:
            for m in (cfg["centers"] if d==100 else [1]):
                key=f"{market}_{d}_{m}"
                b=Basket(d,m,market,cfg["knots"])
                ref=reference(b,cfg,key)
                rows, fits, timing = [],[],[]
                for seed in cfg["pilot_seeds"]:
                    rng=np.random.default_rng(seed_for("pilot",key,seed))
                    z=rng.standard_normal((cfg["pilot_paths"],d))
                    y,xx=features(b,z)
                    coef={k:fit(y,x) for k,x in xx.items()}
                    coef["interpolation"]=b.interpolant()
                    raw,g=raw_payoffs(b,z,rng)
                    raw_beta=fit(raw,g[:,None])[0]
                    fits.append(dict(seed=seed,coefficients={k:v.tolist() for k,v in coef.items()},raw_beta=raw_beta))
                    for rep in range(cfg["repeats"]):
                        rng=np.random.default_rng(seed_for("test",key,seed,rep))
                        z=rng.standard_normal((cfg["paths"],d))
                        y,xx=features(b,z)
                        raw,g=raw_payoffs(b,z,rng)
                        adj={k:y-x@coef[k] for k,x in xx.items()}
                        adj.update(plain=raw,raw_geo=raw-g*raw_beta)
                        for name,values in adj.items():
                            rows.append(dict(method=name,seed=seed,repeat=rep,price=values.mean(),
                                             se=values.std(ddof=1)/np.sqrt(len(values))))
                    if d==100 and m==1:
                        names=["reveal","hybrid","quintic"]
                        for rep in range(6):
                            for i in range(3):
                                method=names[(rep+i)%3]
                                rng=np.random.default_rng(seed_for("timing",key,seed,rep))
                                beta,sec=timed(b,method,rng,cfg["pilot_paths"],None)
                                _,elapsed=timed(b,method,rng,cfg["paths"],beta)
                                timing.append(dict(seed=seed,repeat=rep,method=method,fit=sec,eval=elapsed))
                write_json(args.output/(key+".json"),dict(market=market,d=d,center=m,reference=ref,
                           fits=fits,rows=rows,timing=timing))
                print(key,flush=True)
    write_json(args.output/"completion.json",dict(seconds=perf_counter()-start,
               files={p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()
