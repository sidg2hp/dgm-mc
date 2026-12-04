"""Independent randomized reference refinement after the timed study."""
import argparse
import json
from pathlib import Path

import numpy as np

from .certified import QuantizedSplit
from .provenance import manifest, seed_for, sha256, write_json
from .reveal import fit
from .runtime_study import portfolio
from .split_study import adjusted, sobol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((args.run/"completion.json").read_text())
    cfg = dict(fit=8192, validation=8192, width=65, scrambles=32, power=14)
    write_json(args.output/"manifest.json", manifest(cfg, "python -m dgm_mc.runtime_reference --run "+str(args.run)+" --output "+str(args.output)))
    for group in range(3):
        for index in range(20):
            name = f"{group}_{index}.json"
            if sha256(args.run/name) != original["files"][name]:
                raise ValueError("Original portfolio mismatch")
            b = portfolio(group,index)
            ctrl = QuantizedSplit(b,cfg["width"])
            rng = np.random.default_rng(seed_for("refine_train",name))
            a = b.amplitudes(rng.standard_normal((8192,100)))
            beta = adjusted(ctrl,a)
            poly = fit(b.payoff(a),b.polynomial(a))
            a = b.amplitudes(rng.standard_normal((8192,100)))
            use_split = adjusted(ctrl,a,beta).var() < (b.payoff(a)-b.polynomial(a)@poly).var()
            means = []
            for i in range(cfg["scrambles"]):
                a = b.amplitudes(sobol(100,cfg["power"],seed_for("refine_scramble",name,i)))
                y = adjusted(ctrl,a,beta) if use_split else b.payoff(a)-b.polynomial(a)@poly
                means.append(float(y.mean()))
            write_json(args.output/name,dict(source=original["files"][name],price=np.mean(means),
                       se=np.std(means,ddof=1)/np.sqrt(len(means)),means=means,split=bool(use_split)))
        print("Refined group",group,flush=True)
    write_json(args.output/"completion.json", dict(files={p.name:sha256(p) for p in args.output.glob("*.json")}))


if __name__=="__main__":
    main()

