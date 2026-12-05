"""Plot the leading-error certificate and empirical pricing error for each portfolio."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .provenance import ROOT
from .width_study import PER_GROUP, TARGET


def main():
    fig, ax = plt.subplots(figsize=(6.1, 2.9), layout="constrained")
    for group, color, marker in [(0, "#396686", "o"), (1, "#128376", "^"), (2, "#ac552c", "s")]:
        observations = []
        for index in range(PER_GROUP):
            name = f"{group}_{index}.json"
            run = json.loads((ROOT / "results/width" / name).read_bytes())
            ref = json.loads((ROOT / "results/width_reference" / name).read_bytes())
            width = run["selected"]
            prices = [r["price"] for r in run["rows"] if r["width"] == width]
            rmse = np.sqrt(np.mean((np.asarray(prices) - ref["price"]) ** 2))
            observations.append((run["bounds"][str(width)] / TARGET, rmse / TARGET))
        x, y = np.asarray(observations).T
        ax.scatter(x, y, c=color, marker=marker, s=26, alpha=.79,
                   label=f"{group} large position" + ("" if group == 1 else "s"))
    ax.axhline(1, color=".35", linestyle="--", linewidth=1)
    ax.axvline(1, color=".35", linestyle=":", linewidth=1)
    ax.set(xlim=(0, 1.06), yscale="log", xlabel="Leading-asset SE bound / target",
           ylabel="Total price RMSE / target")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(ROOT / "paper/generated/width_precision.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
