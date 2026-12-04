"""Build manuscript tables and figures from the completed high-dimensional experiments."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .provenance import ROOT, sha256, write_json
from .report import dump_csv, load_verified, summarize_records


def table(path, header, rows):
    text = [r"\begin{tabular}{l" + "r"*(len(header)-1) + "}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    text += [" & ".join(map(str, row)) + r" \\" for row in rows]
    text += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(text)+"\n", encoding="ascii")


def architecture(path):
    fig, ax = plt.subplots(figsize=(7.5, 2.05))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    def box(x, y, label, color):
        ax.text(x, y, label, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=.48", fc=color, ec="#526575", lw=.85))
    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color="#455a67"))
    box(.12,.72,"PDE + payoff\ncollocation", "#e6eff6")
    box(.45,.72,"Gated DGM\nfreeze weights", "#e6eff6")
    box(.84,.72,"Direct price and\nspatial derivatives", "#e6eff6")
    box(.12,.22,"Independent pilot\nfit coefficients", "#f4e9d8")
    box(.45,.22,"Fresh paths\n"+r"$Y,\ G,\ C_\theta$", "#e1f0e7")
    box(.84,.22,"Adjusted mean\nand sampling SE", "#e1f0e7")
    arrow((.24,.72),(.35,.72))
    arrow((.55,.72),(.71,.72))
    arrow((.45,.50),(.45,.43))
    arrow((.26,.22),(.36,.22))
    arrow((.55,.22),(.70,.22))
    arrow((.35,.56),(.23,.39))
    fig.tight_layout(pad=.2)
    fig.savefig(path,bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"paper/generated")
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    results = ROOT/"results"
    lineage = {}
    all_rows, central, direct = [], [], []
    seed_stats = defaultdict(list)
    for name in ["high_dim_screen","d100_budget"]:
        folder = results/name
        data = load_verified(folder)
        lineage[name] = sha256(folder/"completion.json")
        config = data["manifest"]["config"]
        models = {p.stem:json.loads(p.read_text()) for p in (folder/"models").glob("*.json")}
        steps = config["training"]["steps"]
        summaries = summarize_records(data["records"],models)
        for row in summaries:
            all_rows.append(dict(steps=steps,**row))
        for d in config["dimensions"]:
            by_method = {r["method"]:r for r in summaries if r["scenario"]==f"d{d}_m1"}
            methods = ["MC","Neural fixed","Neural pilot","Geometric CV","Combined CV","RQMC"]
            central.append([d,steps]+[f"{1e4*by_method[m]['rms_reported_se']:.2f}" for m in methods])
            norms = []
            for s in config["training_seeds"]:
                vals = [v for v in data["direct_prices"] if v["d"]==d and v["training_seed"]==s]
                pred = np.array([v["price"] for v in vals])
                ref = np.array([v["reference_price"] for v in vals])
                norms.append(100*np.linalg.norm(pred-ref)/np.linalg.norm(ref))
                vals = [r for r in data["records"] if r.get("training_seed")==s and
                        r["scenario"]==f"d{d}_m1" and r["method"]=="Neural pilot"]
                seed_stats[(d,steps)].append(np.sqrt(mean(r["se"]**2 for r in vals))*1e4)
            direct.append([d,steps,*[f"{v:.1f}" for v in norms],
                           f"{mean(models[f'dgm_d{d}_seed{s}']['seconds'] for s in config['training_seeds']):.1f}"])
    dump_csv(out/"high_dim_summary.csv",all_rows)
    table(out/"high_dim.tex",["$d$","Steps","MC","Fixed","Fitted","Geo.","Both","RQMC"],central)
    table(out/"high_dim_direct.tex",["$d$","Steps","Seed 11","Seed 29","Seed 47","Train (s)"],direct)
    fig,axes = plt.subplots(1,2,figsize=(7.2,2.65))
    for method,label,marker in [("MC","MC","o"),("Neural pilot","DGM fitted","s"),
                                ("Combined CV","Combined","D"),("Geometric CV","Geometric","x")]:
        rows = [r for r in all_rows if r["steps"]==40 and r["scenario"]==f"d{r['d']}_m1" and r["method"]==method]
        axes[0].plot([r["d"] for r in rows],[r["rms_reported_se"] for r in rows],marker=marker,label=label)
    axes[0].set(yscale="log",xlabel="Assets",ylabel="RMS sampling SE",xticks=[25,50,100])
    axes[0].legend(fontsize=7,ncol=2)
    for i, seed in enumerate([11,29,47]):
        axes[1].plot([0,1],[seed_stats[(100,k)][i] for k in (40,400)],marker="o",label=str(seed))
    axes[1].set(xticks=[0,1],xticklabels=["40","400"],xlabel="Training steps at 100 assets",
                ylabel=r"Fitted DGM SE ($\times10^{-4}$)")
    axes[1].legend(title="Seed",fontsize=7,title_fontsize=7)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"high_dim.pdf",bbox_inches="tight")
    plt.close(fig)
    architecture(out/"architecture.pdf")
    for workload in ("latency", "latency_half"):
        comparison = results/workload/"comparison.json"
        timing = json.loads(comparison.read_text())
        if timing["source_completion"] != lineage["d100_budget"]:
            raise ValueError("Latency experiment source mismatch")
        rows = []
        for name in ["combined","geometric"]:
            vals = [v for v in timing["records"] if v["method"]==name]
            rows.append([name,vals[0]["paths"],f"{1000*median(v['seconds'] for v in vals):.1f}",
                         f"{1e4*np.sqrt(mean(v['se']**2 for v in vals)):.2f}",
                         f"{1e4*np.sqrt(mean((v['price']-timing['reference'])**2 for v in vals)):.2f}"])
        table(out/(workload+".tex"),["Method","Eval. paths","Median ms","RMS SE","RMSE"],rows)
        # Resample paired trials within each frozen checkpoint. This quantifies
        # evaluation-path variability conditional on this particular reference.
        errors = {(v["training_seed"], v["repeat"], v["method"]):
                  (v["price"]-timing["reference"])**2 for v in timing["records"]}
        groups = sorted({seed for seed, _, _ in errors})
        values = np.array([[[errors[s, k, name] for name in ("combined", "geometric")]
                            for k in range(24)] for s in groups])
        rng = np.random.default_rng(91503)
        idx = rng.integers(24, size=(10000, len(groups), 24))
        means = values[np.arange(len(groups))[None, :, None], idx].mean(axis=(1, 2))
        ratios = np.sqrt(means[:, 0]/means[:, 1])
        interval = np.quantile(ratios, [.025, .975])
        (out/(workload+"_interval.tex")).write_text(
            f"[{interval[0]:.2f}, {interval[1]:.2f}]", encoding="ascii")
        lineage[workload] = sha256(comparison)
    write_json(out/"high_dim_lineage.json",lineage)


if __name__ == "__main__":
    main()

