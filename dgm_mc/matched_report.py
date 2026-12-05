"""Derive fixed-count and matched-time comparisons from archived seed records."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("plain", "geometric", "geo_vanilla", "pde", "variance")
LABELS = ("Plain", "Geometric", "Geometric + vanilla", "Geometric + PDE", "Geometric + variance")


def summarize(record, directory):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{llrrrrr}\toprule",
        r"Payoff & Estimator & Fixed SE & Timed RMSE & Paths & Query (ms) & Pilot (ms) \\ \midrule",
    ]
    detail = []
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
