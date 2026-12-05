"""Frozen prospective width policy and independent portfolio evaluation."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .certified import QuantizedSplit
from .provenance import manifest, seed_for, sha256, write_json
from .reveal import Basket
from .split_study import adjusted

WIDTHS = (9, 25, 65)
N = 1024
TARGET = 1e-6
PER_GROUP = 16
REPEATS = 8
D = 100


def choose(errors):
    return next((j for j in WIDTHS if errors[j] <= TARGET), WIDTHS[-1])


def portfolio(group, index):
    rng = stream("portfolio", group, index)
    spots = np.exp(rng.uniform(-.22, .22, D))
    vol = rng.uniform(.23, .60, D)
    weights = rng.uniform(.5, 1.5, D)
    weights /= weights.sum()
    if group:
        heavy = rng.uniform(.35, .55)
        weights[group:] *= (1-heavy)/weights[group:].sum()
        weights[:group] = heavy/group
    common = rng.uniform(.02, .16)
    return Basket.from_factors(spots, weights, vol, common)


def stream(*labels):
    return np.random.default_rng(seed_for("prospective_width_v1", *labels))


def gap(net, total):
    spline = np.maximum(total[:, None]-net.knots, 0) @ net.slopes[1:]
    from .reveal import STRIKE, call
    return call(total, STRIKE, net.basket.common) - spline


def leading_mse(net, a, second):
    # The squared difference of two conditionally iid gaps estimates twice
    # their conditional variance. The conditional centering term cancels.
    total = a.sum(axis=1)
    other = a[:, 1:].sum(axis=1) + second
    return np.mean((gap(net, total)-gap(net, other))**2)/(2*N)


def pair(b, rng, n):
    a = b.amplitudes(rng.standard_normal((n, D)))
    second = b.mass[0]*np.exp(b.vol[0]*rng.standard_normal(n)-.5*b.vol[0]**2)
    return a, second


def run(group, index):
    b = portfolio(group, index)
    start = perf_counter()
    nets = {j: QuantizedSplit(b, j) for j in WIDTHS}
    bounds = {j: net.delta/(2*np.sqrt(N)) for j, net in nets.items()}
    selected = choose(bounds)
    bound_seconds = perf_counter()-start
    start = perf_counter()
    pilot, second = pair(b, stream("selection", group, index), 256)
    empirical = {j: np.sqrt(leading_mse(net, pilot, second)) for j, net in nets.items()}
    pilot_width = choose(empirical)
    pilot_seconds = perf_counter()-start + bound_seconds
    rows = []
    for rep in range(REPEATS):
        # Identical paths across candidates, disjoint from selection.
        key = (group, index, rep)
        for offset in range(len(WIDTHS)):
            j = WIDTHS[(rep+index+offset) % len(WIDTHS)]
            net = nets[j]
            start = perf_counter()
            fit_paths = b.amplitudes(stream("fit", *key).standard_normal((512, D)))
            beta = adjusted(net, fit_paths)
            a = b.amplitudes(stream("test", *key).standard_normal((N, D)))
            residual = adjusted(net, a, beta)
            total_mse = np.var(residual, ddof=1)/N
            seconds = perf_counter()-start
            second = b.mass[0]*np.exp(b.vol[0]*stream("test_twin", *key).standard_normal(N)-.5*b.vol[0]**2)
            rows.append(dict(rep=rep,width=j,total_mse=total_mse,lead_mse=leading_mse(net,a,second),
                             price=residual.mean(),seconds=seconds))
    return dict(group=group,index=index,common=b.common,bounds=bounds,selected=selected,
                pilot_width=pilot_width,pilot_se=empirical,bound_seconds=bound_seconds,
                pilot_seconds=pilot_seconds,rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(widths=WIDTHS, n=N, target=TARGET, per_group=PER_GROUP, repeats=REPEATS,
               d=D,fit=512,selection_pairs=256,groups=[0,1,2])
    write_json(out/"manifest.json",manifest(cfg,"python -m dgm_mc.width_study --output "+str(out)))
    for group in cfg["groups"]:
        for index in range(PER_GROUP):
            write_json(out/f"{group}_{index}.json",run(group,index))
    write_json(out/"completion.json",dict(files={p.name:sha256(p) for p in sorted(out.glob("*.json"))}))


if __name__ == "__main__":
    main()
