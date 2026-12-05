"""Equal-path sensitivity on the twenty single-heavy portfolios of runtime_study."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import roots_hermitenorm
from threadpoolctl import threadpool_limits

from .certified import QuantizedSplit
from .provenance import ROOT, manifest, seed_for, sha256, write_json
from .reveal import STRIKE, call, fit, standardized_moments
from .runtime_study import portfolio

METHODS = ("split", "gh64")
CONFIG = dict(group=1, portfolios=20, pilot=768, evaluation=1536, repeats=24,
              deadline=.040, tolerance=1e-6, threads=1, methods=METHODS)


def query(b, method, index, rep, rule):
    start = perf_counter()
    if method == "gh64":
        x, weights = rule
        lead = b.mass[0]*np.exp(b.vol[0]*x-.5*b.vol[0]**2)
        mean = b.mass[1:].sum()
        sd = np.sqrt(b.variance[1:].sum())
        moments = standardized_moments(b.mass[1:], b.vol[1:], sd)
    else:
        net = QuantizedSplit(b, 65)

    def draw(n, stage):
        rng = np.random.default_rng(seed_for("equal_paths", index, rep, stage))
        bulk_assets = b.mass[1:]*np.exp(b.vol[1:]*rng.standard_normal((n, 99))-.5*b.vol[1:]**2)
        if method == "split":
            leading = b.mass[0]*np.exp(b.vol[0]*rng.standard_normal(n)-.5*b.vol[0]**2)
            a = np.column_stack((leading, bulk_assets))
            h, p = net.heads(a)
            return b.payoff(a)-h@net.slopes, p
        bulk = bulk_assets.sum(axis=1)
        q = (bulk-mean)/sd
        p = np.column_stack([q**j-moments[j-1] for j in range(1, 6)])
        return call(bulk[:, None]+lead, STRIKE, b.common)@weights, p

    y, p = draw(CONFIG["pilot"], "pilot")
    beta = fit(y, p)
    y, p = draw(CONFIG["evaluation"], "evaluation")
    residual = y-p@beta
    price = residual.mean()
    se = residual.std(ddof=1)/np.sqrt(len(y))
    return dict(method=method, repeat=rep, price=price, se=se,
                seconds=perf_counter()-start, beta=beta.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"manifest.json", manifest(CONFIG, "python -m dgm_mc.equal_paths --output "+str(args.output)))
    refs = ROOT/"results"/"runtime_reference"
    hashes = json.loads((refs/"completion.json").read_text())["files"]
    with threadpool_limits(limits=1):
        nodes, weights = roots_hermitenorm(64)
        rule = nodes, weights/np.sqrt(2*np.pi)
        for method in METHODS:
            query(portfolio(1, -1), method, -1, 0, rule)
        for index in range(CONFIG["portfolios"]):
            name = f"1_{index}.json"
            if sha256(refs/name) != hashes[name]:
                raise ValueError("Reference digest mismatch")
            b = portfolio(1, index)
            rows = []
            for rep in range(CONFIG["repeats"]):
                for offset in range(2):
                    method = METHODS[(index+rep+offset)%2]
                    rows.append(query(b, method, index, rep, rule))
            write_json(args.output/name, dict(index=index, reference_sha256=hashes[name], rows=rows))
    write_json(args.output/"completion.json", dict(files={p.name:sha256(p) for p in args.output.glob("*.json")}))


if __name__ == "__main__":
    main()
