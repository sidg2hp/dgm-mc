"""Replay the independent fixed-path evaluation of every archived gradient."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .matched_payoffs import SEEDS, sample
from .neural import PriceNetwork, gradient_callback


def verify(directory):
    torch.set_num_threads(1)
    study = json.loads((directory / "study.json").read_text())
    rows = study["results"]
    inventory = directory / "checksums.json"
    if inventory.exists():
        for name, digest in json.loads(inventory.read_text()).items():
            if sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Matched experiment checksum mismatch: {name}")
    if len(rows) != 50 or sum(len(row["queries"]) for row in rows) != 600:
        raise ValueError("Incomplete matched-objective records")
    seen = set()
    for row in rows:
        kind, method, seed = row["payoff"], row["method"], row["seed"]
        key = (kind, method, seed)
        if key in seen:
            raise ValueError(f"Duplicate cell: {key}")
        seen.add(key)
        callback = None
        if method in ("pde", "variance"):
            model = PriceNetwork(5, 16, 1)
            weights = torch.load(directory / f"{kind}-{method}-{seed}.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(weights)
            callback = gradient_callback(model.eval().requires_grad_(False))
        rng = np.random.default_rng(410000 + SEEDS.index(seed))
        y, c = sample(rng, 8192, kind, method, callback, fixed=True)
        adjusted = y - c @ row["beta"]
        np.testing.assert_allclose([adjusted.mean(), adjusted.std(ddof=1)/np.sqrt(len(y))],
                                   [row["fixed_mean"], row["fixed_se"]], rtol=1e-9, atol=1e-12)
    expected = {(kind, method, seed) for kind in ("arithmetic", "max")
                for method in ("plain", "geometric", "geo_vanilla", "pde", "variance") for seed in SEEDS}
    if seen != expected:
        raise ValueError("Missing factorial cells")
    print("Replayed 50 fixed-path estimates including 20 matched-objective checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("results/matched_payoffs"))
    verify(parser.parse_args().study)
