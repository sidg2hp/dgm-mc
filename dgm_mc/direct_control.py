"""Compare two learned predictable controls on identical 100-asset paths."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .checkpoint import load_model
from .estimators import fit_controls, path_samples, summarize
from .market import Market, payoff
from .neural import gradient_callback
from .provenance import seed_for, sha256, write_json
from .report import load_verified


class Exposure(nn.Module):
    """Shared exposure to each asset, conditioned on permutation-invariant features."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1)).double()

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def features(t, x):
    return np.stack((np.full(x.shape[:-1], t), x.mean(axis=-1),
                     x.std(axis=-1)), axis=-1)


def train(market, seed, updates, batch, steps):
    torch.manual_seed(seed)
    model = Exposure()
    rng = np.random.default_rng(seed_for("direct_train", seed))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    dt = market.maturity / steps
    diffusion = market.diffusion
    elapsed = perf_counter()
    for _ in range(updates):
        x = np.tile(market.log_spot, (batch, 1))
        inputs, innovations = [], []
        for j in range(steps):
            t = j * dt
            inputs.append(features(t, x))
            noise = (rng.standard_normal(x.shape) * np.sqrt(dt)) @ diffusion.T
            innovations.append(np.exp(-market.rate * t) * noise.mean(axis=1))
            x = x + dt * market.drift + noise
        # A deterministic shift (the geometric price) cannot affect a variance.
        target = np.exp(-market.rate * market.maturity) * (
            payoff(x, market) - payoff(x, market, "geometric"))
        weights = model(torch.from_numpy(np.stack(inputs)))
        control = (weights * torch.from_numpy(np.stack(innovations))).sum(dim=0)
        loss = (torch.from_numpy(target) - control).var()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), perf_counter() - elapsed


def callback(model):
    def grad(t, x):
        with torch.no_grad():
            exposure = model(torch.from_numpy(features(t, x))).numpy()
        return np.broadcast_to(exposure[:, None] / x.shape[1], x.shape)
    return grad


def evaluate(market, dgm, direct, seed, namespace):
    for repeat in range(24):
        samples = {}
        for role in ("pilot", "test"):
            stream = seed_for(*namespace, seed, repeat, role)
            y, d = path_samples(market, 1024, 8, stream, gradient_callback(dgm))
            other_y, c = path_samples(market, 1024, 8, stream, callback(direct))
            np.testing.assert_array_equal(y, other_y)
            np.testing.assert_array_equal(d[:, 0], c[:, 0])
            samples[role] = y, dict(geometric=c[:, :1], dgm=d, direct=c)
        yp, pilot = samples["pilot"]
        yt, test = samples["test"]
        for method in pilot:
            beta = fit_controls(yp, pilot[method])
            yield dict(seed=seed, repeat=repeat, method=method,
                       beta=beta.tolist(), **summarize(yt - test[method] @ beta))


def experiment(run, output):
    data = load_verified(run)
    ref = data["references"]["d100_m1"]
    market = Market(**ref["market"])
    output.mkdir(parents=True, exist_ok=False)
    rows, fits = [], []
    for metadata in sorted((run / "models").glob("*.json")):
        dgm, _, info = load_model(metadata)
        seed = info["seed"]
        direct, seconds = train(market, seed, 400, 32, 8)
        weights = output / f"exposure_{seed}.json"
        write_json(weights, {k: v.tolist() for k, v in direct.state_dict().items()})
        fits.append(dict(seed=seed, dgm_seconds=info["seconds"], direct_seconds=seconds,
                         dgm_checkpoint=info["checkpoint_sha256"], direct_sha256=sha256(weights)))
        rows.extend(evaluate(market, dgm, direct, seed, ("paired_direct_control",)))
    write_json(output / "comparison.json", dict(reference=ref["price"], reference_se=ref["se"],
               updates=400, batch=32, steps=8, pilot_paths=1024, test_paths=1024,
               repeats=24, fits=fits, records=rows))


def transfer(run, study):
    refs = load_verified(run)["references"]
    fits = {r["seed"]: r for r in json.loads((study / "comparison.json").read_text())["fits"]}
    cases = {}
    for key in ("d100_m0.85", "d100_m1.15"):
        ref = refs[key]
        rows = []
        for metadata in sorted((run / "models").glob("*.json")):
            dgm, _, info = load_model(metadata)
            seed = info["seed"]
            weights = study / f"exposure_{seed}.json"
            if sha256(weights) != fits[seed]["direct_sha256"] or info["checkpoint_sha256"] != fits[seed]["dgm_checkpoint"]:
                raise ValueError("Transfer weights differ from central fits")
            direct = Exposure()
            direct.load_state_dict({k: torch.tensor(v, dtype=torch.float64)
                                    for k, v in json.loads(weights.read_text()).items()})
            rows.extend(evaluate(Market(**ref["market"]), dgm, direct.eval(), seed,
                                 ("direct_transfer", key)))
        cases[key] = dict(reference=ref["price"], reference_se=ref["se"], records=rows)
    write_json(study / "transfer.json", cases)


def table(study, destination):
    data = json.loads((study / "comparison.json").read_text())
    transfer_rows = json.loads((study / "transfer.json").read_text())
    if set(transfer_rows) != {"d100_m0.85", "d100_m1.15"}:
        raise ValueError("Missing transfer scenario")
    required = {(seed, repeat, method) for seed in (11, 29, 47) for repeat in range(24)
                for method in ("geometric", "dgm", "direct")}
    for case in [data, *transfer_rows.values()]:
        rows = case["records"]
        observed = {(r["seed"], r["repeat"], r["method"]) for r in rows}
        if observed != required or len(rows) != len(required):
            raise ValueError("Incomplete or duplicate matched measurements")
        if any(r["units"] != 1024 or not np.isclose(r["variance"], 1024*r["se"]**2)
               for r in rows):
            raise ValueError("Sampling units or recorded standard errors disagree")
    for fit in data["fits"]:
        if sha256(study / f"exposure_{fit['seed']}.json") != fit["direct_sha256"]:
            raise ValueError("Direct-control weight hash mismatch")
    header = [r"\begin{tabular}{lrrr}\toprule",
              r"Estimator & RMS SE & RMSE & Training (s) \\ \midrule"]
    names = {"geometric": "Geometric", "dgm": "Geometric + DGM", "direct": "Geometric + direct"}
    for key, name in names.items():
        rows = [r for r in data["records"] if r["method"] == key]
        rms = np.sqrt(np.mean([r["se"] ** 2 for r in rows]))
        rmse = np.sqrt(np.mean([(r["price"] - data["reference"]) ** 2 for r in rows]))
        time = "--" if key == "geometric" else "%.1f" % np.median(
            [r[key + "_seconds"] for r in data["fits"]])
        header.append(f"{name} & {1e4*rms:.2f} & {1e4*rmse:.2f} & {time} " + r"\\")
    # Keep each held-out pilot/test pair together and condition on the three fits.
    sample = {}
    seeds = sorted({r["seed"] for r in data["records"]})
    for key in ("direct", "dgm"):
        sample[key] = np.array([[r["se"] ** 2 for r in sorted(
            (r for r in data["records"] if r["method"] == key and r["seed"] == seed),
            key=lambda row: row["repeat"])] for seed in seeds])
    rng = np.random.default_rng(seed_for("direct_control_paired_interval"))
    count = sample["direct"].shape[1]
    draws = rng.integers(count, size=(10000, len(seeds), count))
    def resample(method):
        return sample[method][np.arange(len(seeds))[None, :, None], draws].mean(axis=(1, 2))
    low, high = np.quantile(np.sqrt(resample("direct") / resample("dgm")), [0.025, 0.975])
    header.append(r"\midrule\multicolumn{4}{l}{Direct/DGM RMS SE, paired 95\% interval: "
                  + f"[{low:.3f}, {high:.3f}]" + r"} \\")
    header.extend([r"\midrule", r"Transferred RMS SE & Geometric & + DGM & + direct \\"])
    for key, case in transfer_rows.items():
        values = [np.sqrt(np.mean([row["se"]**2 for row in case["records"]
                                   if row["method"] == name])) for name in names]
        header.append("$m=" + key.split("_m")[1] + "$ & "
                      + " & ".join(f"{1e4*v:.2f}" for v in values) + r" \\")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join([*header, r"\bottomrule\end{tabular}", ""]), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Verified DGM budget run for fresh training")
    parser.add_argument("--transfer-from", type=Path, help="Score saved fits at low/high spots")
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.run:
        experiment(args.run, args.study)
    if args.transfer_from:
        transfer(args.transfer_from, args.study)
    if args.table:
        table(args.study, args.table)
