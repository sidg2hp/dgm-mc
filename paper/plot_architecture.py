"""Render the implemented DGM architecture and the two uses of its price surface."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def diagram(output):
    fig, ax = plt.subplots(figsize=(9, 3.1))
    ax.set(xlim=(0, 10), ylim=(0, 3.65))
    ax.axis("off")

    def box(x, y, w, h, title, detail, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                   facecolor=fill, edgecolor="#536572", linewidth=0.9))
        ax.text(x+w/2, y+0.67*h, title, fontsize=10, ha="center", va="center", fontweight="bold")
        ax.text(x+w/2, y+0.26*h, detail, fontsize=9, ha="center", va="center")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.05, color="#314b59", shrinkA=0, shrinkB=0))

    def connect(points):
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, linewidth=1.05, color="#314b59")
        arrow(*points[-2], *points[-1])

    box(.12, 2.32, 1.67, .78, "Input", "time, log spots", "#f4f6f8")
    box(2.27, 2.32, 1.65, .78, "Embedding", "tanh affine map", "#e9f2f3")
    box(4.42, 2.32, 2.40, .78, "Gated blocks", "carry, update, reset", "#e9f2f3")
    box(7.36, 2.32, 2.45, .78, "Price surface", "linear readout", "#d9eceb")
    arrow(1.84,2.71,2.21,2.71);arrow(3.97,2.71,4.36,2.71);arrow(6.87,2.71,7.30,2.71)
    connect([(.95,3.15),(.95,3.46),(5.62,3.46),(5.62,3.15)])
    ax.text(3.24,3.52,"input to every block",fontsize=8,va="center",ha="center",backgroundcolor="white")
    box(.12, .45, 2.24, .82, "Direct valuation", "price, Delta, Gamma", "#f4f6f8")
    box(3.02, .45, 2.26, .82, "Log-price gradient", "at each left endpoint", "#d9eceb")
    box(5.66, .45, 1.81, .82, "Pilot paths", "fit coefficients", "#f4f6f8")
    box(7.95, .45, 1.86, .82, "Fresh paths", "price and SE", "#f4f6f8")
    connect([(8.58,2.27),(8.58,1.86),(1.24,1.86),(1.24,1.32)])
    arrow(4.15,1.86,4.15,1.32);arrow(5.33,.86,5.60,.86);arrow(7.52,.86,7.89,.86)
    connect([(4.15,.40),(4.15,.14),(8.88,.14),(8.88,.40)])
    ax.text(6.6,.13,"reuse frozen gradient",fontsize=8,va="center",ha="center",backgroundcolor="white")
    fig.subplots_adjust(0,0,1,1)
    fig.savefig(output,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


if __name__ == "__main__":
    diagram(Path(__file__).parent / "generated/architecture_final.pdf")
