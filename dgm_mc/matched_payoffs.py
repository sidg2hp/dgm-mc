"""Matched price-gradient objectives and deadline-limited pricing queries."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
import torch

from .market import equicorrelated, geometric_price, payoff
from .neural import PriceNetwork, gradient_callback, residual

MARKET = equicorrelated(5)
B = MARKET.diffusion
DRIFT = MARKET.drift
DT = 1 / 8
DISC = np.exp(-MARKET.rate)
GEO = geometric_price(MARKET)[0]
VANILLA = geometric_price(equicorrelated(1))[0]
SEEDS = (11, 29, 47, 71, 97)
METHODS = ("plain", "geometric", "geo_vanilla", "pde", "variance")


def target(x, kind):
    values = x.exp()
    underlying = values.mean(-1) if kind == "arithmetic" else values.amax(-1)
    return (underlying - 1).clamp_min(0)


def exposure(model, x, t):
    xx = x.reshape(-1, MARKET.d).detach().requires_grad_()
    u = model(t.reshape(-1, 1), xx)
    return torch.autograd.grad(u.sum(), xx, create_graph=True)[0].reshape_as(x)


def training_loss(model, rng, kind, objective):
    n = 64
    options = dict(generator=rng, dtype=torch.float64)
    if objective == "pde":
        t = torch.rand(n, 1, **options).requires_grad_()
        x = (.3 * torch.randn(n, 5, **options)).requires_grad_()
        terminal = .3 * torch.randn(n, 5, **options)
        error = model(torch.ones_like(t), terminal).flatten() - target(terminal, kind)
        return residual(model, t, x, MARKET).square().mean() + 10 * error.square().mean()
    noise = torch.randn(n, 8, 5, **options) @ torch.from_numpy(B.T.copy()) * np.sqrt(DT)
    end = (noise + torch.from_numpy(DRIFT) * DT).cumsum(1)
    left = torch.cat([torch.zeros_like(end[:, :1]), end[:, :-1]], dim=1)
    times = torch.arange(8, dtype=torch.float64)[None, :].expand(n, -1) * DT
    grad = exposure(model, left, times)
    integral = ((grad * noise).sum(-1) * (-MARKET.rate * times).exp()).sum(1)
    return (DISC * target(end[:, -1], kind) - integral).var()


def fit(kind, objective, seed):
    def setup(s):
        torch.manual_seed(s)
        model = PriceNetwork(5, 16, 1)
        return model, torch.optim.Adam(model.parameters(), lr=.001), torch.Generator().manual_seed(s + 110000)

    def update(model, opt, gen):
        opt.zero_grad()
        loss = training_loss(model, gen, kind, objective)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return loss.item()

    start = perf_counter()
    update(*setup(seed + 20000))
    model, opt, gen = setup(seed)
    setup_seconds = perf_counter() - start
    start = perf_counter()
    steps = 0
    while steps == 0 or perf_counter() - start < 8:
        loss = update(model, opt, gen)
        steps += 1
    elapsed = perf_counter() - start
    model.eval().requires_grad_(False)
    return gradient_callback(model), dict(seconds=elapsed, steps=steps, loss=loss, setup_seconds=setup_seconds), model


def sample(rng, n, kind, method, callback=None, fixed=False):
    if callback is not None or fixed:
        noise = rng.standard_normal((n, 8, 5)) @ B.T * np.sqrt(DT)
        end = np.cumsum(noise + DT * DRIFT, axis=1)
        x = end[:, -1]
    else:
        x = rng.standard_normal((n, 5)) @ B.T + DRIFT
    y = DISC * payoff(x, MARKET, kind)
    cols = []
    if method != "plain":
        cols.append(DISC * payoff(x, MARKET, "geometric") - GEO)
    if method == "geo_vanilla":
        cols.append(DISC * np.maximum(np.exp(x) - 1, 0).mean(1) - VANILLA)
    if callback is not None:
        integral = np.zeros(n)
        for k in range(8):
            left = np.zeros_like(x) if k == 0 else end[:, k - 1]
            integral += np.exp(-MARKET.rate * DT * k) * (callback(k * DT, left) * noise[:, k]).sum(1)
        cols.append(integral)
    return y, np.column_stack(cols) if cols else np.empty((n, 0))


def coefficients(y, controls):
    return np.linalg.lstsq(controls - controls.mean(0), y - y.mean(), rcond=None)[0]


def reference(kind):
    values = []
    for i in range(16):
        unit = qmc.Sobol(5, scramble=True, seed=810000 + i).random_base2(15)
        x = ndtri(unit) @ B.T + DRIFT
        values.append(float(DISC * payoff(x, MARKET, kind).mean()))
    return dict(value=np.mean(values), se=np.std(values, ddof=1)/4, scrambles=values)


def evaluate(kind, method, callback, index):
    start = perf_counter()
    sample(np.random.default_rng(610000 + index), 128, kind, method, callback)
    warmup_seconds = perf_counter() - start
    start = perf_counter()
    y, controls = sample(np.random.default_rng(510000 + index), 4096, kind, method, callback, fixed=True)
    beta = coefficients(y, controls)
    pilot_seconds = perf_counter() - start
    y, controls = sample(np.random.default_rng(410000 + index), 8192, kind, method, callback, fixed=True)
    adjusted = y - controls @ beta
    queries = []
    for repeat in range(12):
        start = perf_counter()
        rng = np.random.default_rng(310000 + 100 * index + repeat)
        total = 0.
        count = 0
        while count == 0 or perf_counter() - start < .25:
            y, controls = sample(rng, 128, kind, method, callback)
            total += (y - controls @ beta).sum()
            count += len(y)
        estimate = total / count
        queries.append(dict(estimate=estimate, n=count, seconds=perf_counter()-start))
    return dict(beta=beta.tolist(), fixed_mean=adjusted.mean(), fixed_se=adjusted.std(ddof=1)/np.sqrt(len(adjusted)),
                pilot_seconds=pilot_seconds, warmup_seconds=warmup_seconds, queries=queries)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    record = dict(cpu=platform.processor(), torch=torch.__version__, numpy=np.__version__, results=[])
    record["references"] = {kind:reference(kind) for kind in ("arithmetic", "max")}
    for i, seed in enumerate(SEEDS):
        for j, kind in enumerate(("arithmetic", "max")):
            methods = list(METHODS)
            if (i+j) % 2:
                methods[-2:] = reversed(methods[-2:])
            for method in methods:
                callback = None
                row = dict(seed=seed, payoff=kind, method=method)
                if method in ("pde", "variance"):
                    callback, row["training"], model = fit(kind, method, seed)
                    torch.save(model.state_dict(), out / f"{kind}-{method}-{seed}.pt")
                row.update(evaluate(kind, method, callback, i))
                record["results"].append(row)
            print(seed, kind, flush=True)
            (out / "study.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().output)
