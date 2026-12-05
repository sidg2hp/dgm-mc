"""Score the frozen width policies against independently scrambled price references."""
import argparse
import json
from pathlib import Path

import numpy as np

from .provenance import ROOT, manifest, sha256, write_json
from .split_study import reference
from .width_study import PER_GROUP, TARGET, portfolio


def generate(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "manifest.json", manifest(
        dict(scrambles=16, scramble_power=13, fit=8192, validation=8192),
        "python -m dgm_mc.width_reference --generate"))
    receipts = json.loads((source / "completion.json").read_text())["files"]
    for group in range(3):
        for index in range(PER_GROUP):
            name = f"{group}_{index}.json"
            if sha256(source / name) != receipts[name]:
                raise ValueError(f"Width record mismatch: {name}")
            result = reference(portfolio(group, index), "width_ref_" + name)
            write_json(dest / name, dict(width_sha256=receipts[name], **result))
    write_json(dest / "completion.json", dict(files={
        p.name: sha256(p) for p in sorted(dest.glob("*.json"))}))


def score(source, dest):
    receipt = json.loads((dest / "completion.json").read_text())["files"]
    counts = np.zeros((3, 3), dtype=int)
    ref_errors = []
    for group in range(3):
        for index in range(PER_GROUP):
            name = f"{group}_{index}.json"
            ref = json.loads((dest / name).read_text())
            if sha256(dest / name) != receipt[name] or sha256(source / name) != ref["width_sha256"]:
                raise ValueError(f"Unmatched reference: {name}")
            data = json.loads((source / name).read_text())
            ref_errors.append(ref["se"])
            for j, width in enumerate((data["selected"], data["pilot_width"], 65)):
                prices = np.array([r["price"] for r in data["rows"] if r["width"] == width])
                lo, hi = ref["price"] - 2*ref["se"], ref["price"] + 2*ref["se"]
                def mse(x):
                    return np.mean((prices - x)**2)
                counts[j] += np.array([max(mse(lo), mse(hi)), mse(ref["price"]),
                                       mse(np.clip(prices.mean(), lo, hi))]) <= TARGET**2
    print("Policies: certificate, pilot, fixed65. Columns: certain, nominal, possible")
    print(counts)
    print("Median and maximum reference SE:", np.median(ref_errors), max(ref_errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT / "results/width")
    parser.add_argument("--output", type=Path, default=ROOT / "results/width_reference")
    args = parser.parse_args()
    if args.generate:
        generate(args.source, args.output)
    score(args.source, args.output)
