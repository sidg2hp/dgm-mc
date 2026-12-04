"""Render the spot-Gamma comparison from the archived one-asset evaluations."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(data, output):
    with data.open(newline="") as source:
        rows = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharex=True, sharey=True)
    for ax, t in zip(axes, (0.0, 0.9)):
        curves = []
        for seed in (11, 29, 47):
            subset = sorted(
                (r for r in rows if r["model"] == f"dgm_d1_seed{seed}" and float(r["time"]) == t),
                key=lambda r: float(r["spot"]),
            )
            spots = [float(r["spot"]) for r in subset]
            reference = [float(r["reference_gamma"]) for r in subset]
            curves.append([float(r["gamma"]) for r in subset])
        ax.fill_between(spots, np.min(curves, axis=0), np.max(curves, axis=0),
                        color="#54a6a1", alpha=.30, label="DGM seed range")
        ax.plot(spots, np.mean(curves, axis=0), color="#087c76", lw=1.7, label="DGM mean")
        ax.plot(spots, reference, color="#312a31", ls="--", lw=1.4, label="Analytic")
        ax.axhline(0, lw=.6, color="#888888")
        ax.set(title=f"t = {t:.1f}", xlabel="Spot / strike", xlim=(.6, 1.4))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Spot Gamma")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", metadata={"Creator": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.data, args.output)
