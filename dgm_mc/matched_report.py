"""Derive fixed-count and matched-time comparisons from archived seed records."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

METHODS = ("plain", "geometric", "geo_vanilla", "pde", "variance")
LABELS = ("Plain", "Geometric", "Geometric + vanilla", "Geometric + PDE", "Geometric + variance")


def best_of_quadrature():
    """Condition on the maximum idiosyncratic normal, integrating the common shock exactly."""
    dimension, rho, sigma, rate = 5, .3, .2, .05
    common_sd = sigma * np.sqrt(rho)

    def integrand(maximum):
        mean = rate - sigma**2 / 2 + sigma * np.sqrt(1-rho) * maximum
        conditional = np.exp(mean + common_sd**2/2) * ndtr(mean/common_sd + common_sd) - ndtr(mean/common_sd)
        density = dimension * norm.pdf(maximum) * ndtr(maximum)**(dimension-1)
        return np.exp(-rate) * density * conditional

    # Gaussian tails beyond twelve standard deviations are negligible here.
    return quad(integrand, -12, 12, epsabs=1e-13, epsrel=1e-13)[0]


def contrasts(record, kind):
    """Resample matched seeds and, within seed, paired pricing-query indices."""
    rows = [r for r in record["results"] if r["payoff"] == kind]
    seeds = sorted(set(r["seed"] for r in rows))
    ref = record["references"][kind]["value"]
    err = {}
    se = {}
    for method in ("pde", "variance", "geometric", "geo_vanilla"):
        group = sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])
        err[method] = np.array([[(q["estimate"]-ref)**2 for q in r["queries"]] for r in group])
        se[method] = np.array([r["fixed_se"] for r in group])
    rng = np.random.default_rng(970151)
    indices = rng.integers(len(seeds), size=(10000,len(seeds)))
    repeats = rng.integers(12, size=(10000,len(seeds),12))
    result = {}
    for baseline in ("pde", "geometric", "geo_vanilla"):
        a, b = err["variance"], err[baseline]
        sample_a = a[indices[:,:,None], repeats]
        sample_b = b[indices[:,:,None], repeats]
        samples = np.sqrt(sample_a.mean((1,2)) / sample_b.mean((1,2)))
        ratio = se["variance"]/se[baseline]
        result[baseline] = dict(rmse_ratio=np.sqrt(a.mean()/b.mean()), interval=np.quantile(samples,[.025,.975]).tolist(),
                                fixed_se_ratio=np.linalg.norm(se["variance"])/np.linalg.norm(se[baseline]),
                                per_seed_fixed=ratio.tolist())
    return result


def timing_table(record):
    entries = ["| Payoff | Objective | Fit time (s) | Updates | Training warm-up + initialization (s) | Pricing warm-up (ms) |",
               "|---|---|---:|---:|---:|---:|"]
    for kind in ("arithmetic", "max"):
        for method in ("pde", "variance"):
            rows = [r for r in record["results"] if r["payoff"] == kind and r["method"] == method]
            stats = [([r["training"]["seconds"] for r in rows], 3),
                     ([r["training"]["steps"] for r in rows], 0),
                     ([r["training"]["setup_seconds"] for r in rows], 3),
                     ([1000*r["warmup_seconds"] for r in rows], 2)]
            ranges = [f"{min(values):.{digits}f}–{max(values):.{digits}f}" for values, digits in stats]
            entries.append("| " + " | ".join([kind, method, *ranges]) + " |")
    return entries


def study_notes(record, paired):
    rows = record["results"]
    times = [q["seconds"] for r in rows for q in r["queries"]]
    lines = ["# Matched training and pricing budgets", "",
             "The protocol fixed 8 seconds per fit and 250 milliseconds per pricing query. "
             "Each range below spans the five model initializations. "
             "Training setup includes the discarded update and fresh optimizer initialization.",
             "", *timing_table(record), "",
             f"All 600 timed queries took {1000*min(times):.2f}–{1000*max(times):.2f} ms. "
             "The online deadline includes block simulation and aggregation. The reported pilot and training costs apply "
             "once per reusable model and coefficient fit. The archived query times exclude those costs.", "",
             "## Paired contrasts", "",
             "Each ratio divides the directly trained model's error by its comparator's error. "
             "The RMSE interval uses 10,000 paired bootstrap draws resampling five seed groups and twelve "
             "query indices within group. It conditions on the reference value. "
             "Per-seed fixed SE ratios appear in seed order 11, 29, 47, 71, 97.", "",
             "| Payoff | Comparator | RMS fixed SE ratio | Per-seed fixed SE ratios | Timed RMSE ratio | 95% bootstrap interval |",
             "|---|---|---:|---|---:|---|"]
    for kind in ("arithmetic", "max"):
        for method, result in paired[kind].items():
            lo, hi = result["interval"]
            values = ", ".join(f"{v:.3f}" for v in result["per_seed_fixed"])
            lines.append(f"| {kind} | {method} | {result['fixed_se_ratio']:.3f} | {values} | "
                         f"{result['rmse_ratio']:.3f} | {lo:.3f}–{hi:.3f} |")
    lines.extend(["", "## Independent reference checks", ""])
    for kind, ref in record["references"].items():
        lines.append(f"- {kind}: {ref['value']:.9f}, scramble SE {ref['se']:.9f}.")
    lines.extend(["", f"Post hoc one-dimensional best-of quadrature gives {paired['best_of_quadrature']:.9f}. "
                   "All timed ratios use the prespecified Sobol reference."])
    return "\n".join(lines) + "\n"


def summarize(record, directory):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{llrrrrr}\toprule",
        r"Payoff & Estimator & Fixed SE & Timed RMSE & Paths & Query (ms) & Pilot (ms) \\ \midrule",
    ]
    detail = []
    paired = {k:contrasts(record, k) for k in ("arithmetic", "max")}
    paired["best_of_quadrature"] = best_of_quadrature()
    (directory / "matched_contrasts.json").write_text(json.dumps(paired, indent=2) + "\n")
    (directory / "matched_summary.md").write_text(study_notes(record, paired), encoding="utf8")
    for kind, title in (("arithmetic", "Average"), ("max", "Best-of")):
        ref = record["references"][kind]["value"]
        for method, label in zip(METHODS, LABELS):
            rows = [r for r in record["results"] if r["payoff"] == kind and r["method"] == method]
            qs = [q for row in rows for q in row["queries"]]
            rms_se = np.sqrt(np.mean([row["fixed_se"]**2 for row in rows]))
            rmse = np.sqrt(np.mean([(q["estimate"]-ref)**2 for q in qs]))
            paths = np.median([q["n"] for q in qs])
            seconds = np.median([q["seconds"] for q in qs])
            pilot = np.median([r["pilot_seconds"] for r in rows])
            lines.append(f"{title} & {label} & {rms_se*1000:.3f} & {rmse*1000:.3f} & "
                         f"{paths:,.0f} & {seconds*1000:.1f} & {pilot*1000:.1f}" + r" \\")
            for row in rows:
                detail.append(dict(payoff=kind, seed=row["seed"], method=method, fixed_se=row["fixed_se"],
                                   query_rmse=np.sqrt(np.mean([(q["estimate"]-ref)**2 for q in row["queries"]])),
                                   pilot_s=row["pilot_seconds"], warmup_s=row["warmup_seconds"],
                                   train_s=row.get("training", {}).get("seconds", ""),
                                   steps=row.get("training", {}).get("steps", "")))
        if kind == "arithmetic":
            lines.append(r"\midrule")
    lines.append(r"\bottomrule\end{tabular}")
    (directory / "matched_payoffs.tex").write_text("\n".join(lines) + "\n")
    with (directory / "matched_payoffs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=detail[0].keys())
        writer.writeheader()
        writer.writerows(detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("results/matched_payoffs/study.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(json.loads(args.study.read_text()), args.output)
