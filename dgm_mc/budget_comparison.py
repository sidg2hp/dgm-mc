"""Compare the d=100 combined estimator with a latency-calibrated geometric control."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .checkpoint import load_model
from .estimators import fit_controls, path_samples, summarize, terminal_samples
from .market import Market
from .neural import gradient_callback
from .provenance import seed_for, sha256, write_json
from .report import load_verified


def estimate(market, gradient, paths, seed):
    start = perf_counter()
    def draw(n, role):
        stream = seed_for("latency", seed, role)
        if gradient is None:
            y, g = terminal_samples(market, n, stream)
            return y, g[:, None]
        return path_samples(market, n, 8, stream, gradient)

    pilot, controls = draw(1024, "pilot")
    beta = fit_controls(pilot, controls)
    y, c = draw(paths, "test")
    estimate = summarize(y - c @ beta)
    return dict(**estimate, seconds=perf_counter()-start, paths=paths, pilot_paths=1024, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sensitivity", type=Path, help="Repeat at half the geometric count selected in this earlier timing file")
    args = parser.parse_args()
    run = load_verified(args.run)
    torch.set_num_threads(1)
    ref = run["references"]["d100_m1"]
    market = Market(**ref["market"])
    models = [load_model(path) for path in sorted((args.run/"models").glob("*.json"))]
    callbacks = [gradient_callback(model) for model, _, _ in models]
    args.output.mkdir(parents=True, exist_ok=False)
    # Calibrate with independent random streams. Freeze N before scoring any errors.
    grid = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
    if args.sensitivity:
        earlier = json.loads(args.sensitivity.read_text())
        if earlier["source_completion"] != sha256(args.run/"completion.json"):
            raise ValueError("Sensitivity comparison must use the same checkpoints")
        grid = [earlier["selected_paths"] // 2]
    timings = {}
    for n in grid:
        timings[n] = [estimate(market, None, n, seed_for("cal", n, k))["seconds"] for k in range(5)]
    neural_times = [estimate(market, cb, 1024, seed_for("cal_nn", j, k))["seconds"]
                    for j, cb in enumerate(callbacks) for k in range(5)]
    target = median(neural_times)
    paths = min(grid, key=lambda n: abs(median(timings[n])-target))
    rows = []
    for j, (_, _, meta) in enumerate(models):
        for k in range(24):
            seed = seed_for("comparison", meta["seed"], k)
            methods = [("combined", callbacks[j], 1024), ("geometric", None, paths)]
            for method, cb, count in (methods if k % 2 == 0 else reversed(methods)):
                rows.append(dict(method=method, training_seed=meta["seed"], repeat=k,
                                 **estimate(market, cb, count, seed)))
    write_json(args.output/"comparison.json", dict(
        source_completion=sha256(args.run/"completion.json"), reference=ref["price"],
        reference_se=ref["se"], target_seconds=target, calibration_seconds=timings,
        neural_calibration_seconds=neural_times, selected_paths=paths, records=rows))


if __name__ == "__main__":
    main()

