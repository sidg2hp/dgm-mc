"""Verify archived equal-path trials and summarize paired portfolio differences."""
import argparse
import json
from pathlib import Path

import numpy as np

from .provenance import ROOT, seed_for, sha256, write_json
from .equal_paths import CONFIG, METHODS


def summarize(run):
    hashes = json.loads((run/"completion.json").read_text())["files"]
    refs = ROOT/"results"/"runtime_reference"
    if any(sha256(run/name) != digest for name, digest in hashes.items()):
        raise ValueError("Trial digest mismatch")
    markets = []
    for i in range(CONFIG["portfolios"]):
        name = f"1_{i}.json"
        record = json.loads((run/name).read_text())
        if sha256(refs/name) != record["reference_sha256"]:
            raise ValueError("Reference digest mismatch")
        ref = json.loads((refs/name).read_text())
        market = {}
        for method in METHODS:
            rows = sorted((r for r in record["rows"] if r["method"] == method), key=lambda r:r["repeat"])
            if [r["repeat"] for r in rows] != list(range(CONFIG["repeats"])):
                raise ValueError("Incomplete portfolio")
            error = np.array([r["price"]-ref["price"] for r in rows])
            time = np.array([r["seconds"] for r in rows])
            market[method] = dict(rmse=np.sqrt(np.mean(error**2)), latency=time,
                joint=np.mean((np.abs(error)<=CONFIG["tolerance"]) & (time<=CONFIG["deadline"])),
                shifted=[np.mean((error-delta*ref["se"])**2) for delta in (-2,2)])
        markets.append(market)
    rng = np.random.default_rng(seed_for("equal_paths_bootstrap"))
    sample = rng.integers(0,len(markets),(10000,len(markets)))
    def summarize_stat(x, reducer):
        return dict(point=reducer(x,axis=0), ci95=np.quantile(reducer(x[sample],axis=1),[.025,.975]).tolist())
    def field(m, key):
        return np.array([p[m][key] for p in markets])
    ratio = field("gh64","rmse")/field("split","rmse")
    shifted = field("gh64","shifted") < field("split","shifted")
    result = dict(gh_to_split_rmse=summarize_stat(ratio,np.median), gh_wins=int(np.sum(ratio<1)),
                  gh_wins_ref_sensitivity=[int(np.all(shifted,axis=1).sum()),int(np.any(shifted,axis=1).sum())],
                  gh_minus_split_joint=summarize_stat(field("gh64","joint")-field("split","joint"),np.mean))
    for m in METHODS:
        t = 1000*field(m,"latency").flatten()
        result[m] = dict(median_rmse=float(np.median(field(m,"rmse"))),joint=summarize_stat(field(m,"joint"),np.mean),
                         median_ms=float(np.median(t)),p95_ms=float(np.quantile(t,.95)),within_40ms=float(np.mean(t<=40)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=ROOT/"results"/"equal_paths")
    args = parser.parse_args()
    print(json.dumps(summarize(args.run),indent=2))
