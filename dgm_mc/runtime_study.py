"""Equal response-time study with path budgets frozen before test portfolios."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from scipy.special import roots_hermitenorm

from .certified import QuantizedSplit
from .provenance import manifest, seed_for, sha256, write_json
from .reveal import Basket, STRIKE, call, fit
from .split_study import reference


def portfolio(group, index):
    rng = np.random.default_rng(seed_for("runtime_portfolio", group, index))
    d = 100
    spots = np.exp(rng.uniform(-.22, .22, d))
    vol = rng.uniform(.23, .60, d)
    weights = rng.uniform(.5, 1.5, d)
    weights /= weights.sum()
    if group:
        heavy = rng.uniform(.35, .55)
        weights[group:] *= (1-heavy)/weights[group:].sum()
        weights[:group] = heavy/group
    return Basket.from_factors(spots, weights, vol, rng.uniform(.035, .11))


def query(b, method, n, key):
    start = perf_counter()
    rng = np.random.default_rng(key)
    if method != "poly":
        net = QuantizedSplit(b, 65)
    if method.startswith("gh"):
        x, w = roots_hermitenorm(int(method[2:]))
        lead = b.mass[0]*np.exp(b.vol[0]*x-.5*b.vol[0]**2)
        w = w/np.sqrt(2*np.pi)

    def draw(size):
        if method in ("poly", "split"):
            a = b.amplitudes(rng.standard_normal((size,len(b.mass))))
            if method == "poly":
                return b.payoff(a), b.polynomial(a)
            h,p = net.heads(a)
            return b.payoff(a)-h@net.slopes,p
        z = rng.standard_normal((size,len(b.mass)-1))
        bulk = (b.mass[1:]*np.exp(b.vol[1:]*z-.5*b.vol[1:]**2)).sum(axis=1)
        q = (bulk-net.bulk_mean)/net.bulk_sd
        p = np.column_stack([q**j-net.bulk_moments[j-1] for j in range(1,6)])
        return call(bulk[:,None]+lead,STRIKE,b.common)@w,p

    y, x = draw(n//2)
    beta = fit(y,x)
    y, x = draw(n)
    residual = y-x@beta
    price = float(residual.mean())
    se = float(residual.std(ddof=1)/np.sqrt(n))
    return dict(price=price,se=se,seconds=perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    methods=["poly","split","gh16","gh64"]
    cfg=dict(deadline_seconds=.04,portfolios_per_group=20,repeats=12,groups=[0,1,2],
             methods=methods,d=100,calibration_fraction=.80)
    write_json(args.output/"manifest.json",manifest(cfg,"python -m dgm_mc.runtime_study --output "+str(args.output)))
    counts={}
    timings={}
    calibration=portfolio(1,-1)
    for m in methods:
        timings[m]={}
        for n in [256,512,1024,1536,2048,3072,4096,6144,8192]:
            samples=[query(calibration,m,n,seed_for("budget_cal",m,n,k))["seconds"] for k in range(7)]
            timings[m][n]=samples
            if np.quantile(samples,.80)>.032 and n>256:
                break
            counts[m]=n
        counts.setdefault(m,256)
    write_json(args.output/"calibration.json",dict(counts=counts,seconds=timings))
    print("Frozen evaluation counts",counts,flush=True)
    for group in cfg["groups"]:
        for index in range(cfg["portfolios_per_group"]):
            b=portfolio(group,index)
            key=f"{group}_{index}"
            ref=reference(b,"runtime_"+key)
            rows=[]
            for rep in range(cfg["repeats"]):
                for offset in range(len(methods)):
                    m=methods[(offset+rep+index)%len(methods)]
                    start=perf_counter()
                    row=query(b,m,counts[m],seed_for("runtime_eval",group,index,rep))
                    remaining=cfg["deadline_seconds"]-(perf_counter()-start)
                    if remaining>0:
                        sleep(remaining)
                    rows.append(dict(method=m,repeat=rep,response=perf_counter()-start,**row))
            write_json(args.output/(key+".json"),dict(group=group,index=index,rows=rows,
                       weights=b.weights.tolist(),spots=b.spots.tolist(),vol=b.vol.tolist(),
                       common=b.common,reference=ref))
        print("Completed concentration group",group,flush=True)
    write_json(args.output/"completion.json",dict(files={
        p.name:sha256(p) for p in sorted(args.output.glob("*.json"))}))


if __name__=="__main__":
    main()

