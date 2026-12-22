"""Phase 8 figures from the verified trajectory table."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from .intref import NAMES

INK, TEAL, RUST, GREY = "#152e47", "#00796e", "#b54022", "#4b6073"


def trajectory_plots(rows, floor, folder):
    files = []
    selected = next(i for i, r in enumerate(rows) if r["selected"])
    widths = [r["channels"][0] for r in rows]
    steps = np.arange(len(rows))
    proven = np.array([[r[f"{n}_proven_bits"] for r in rows] for n in NAMES])
    observed = np.array([[r[f"{n}_observed_bits"] for r in rows] for n in NAMES])

    def chart(title, subtitle, height):
        fig = Figure(figsize=(11, height), facecolor="white")
        fig.text(.08, 1-.43/height, title, fontsize=19, weight="bold", color=INK)
        fig.text(.08, 1-.76/height, subtitle, fontsize=11, color=GREY)
        return fig

    def save(fig, name):
        fig.savefig(folder / name, dpi=150, facecolor="white")
        files.append(name)

    def style(ax):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=GREY)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ec")

    fig = chart("Validation accuracy as the network shrinks",
                "P is top-1 accuracy at SNR ≥ 0 dB. Pruning proceeds from left to right.", 6)
    ax = fig.add_axes([.09, .18, .87, .59])
    style(ax)
    params = [r["params"] for r in rows]
    for key, label, color, marker in (("val_P", "Float", INK, "o"),
                                      ("int8_val_P", "INT8", TEAL, "s")):
        ax.plot(params, [r[key] for r in rows], color=color, marker=marker, lw=2, label=label)
    ax.invert_xaxis()
    ax.axhline(floor, color=RUST, ls="--", label=f"Float cutoff  {floor:.2%}")
    point = rows[selected]
    ax.scatter([point["params"]], [point["val_P"]], s=160, facecolors="none",
               edgecolors=RUST, linewidths=1.8, zorder=4)
    ax.annotate(f"Selected  ·  {point['params']:,} parameters", (point["params"], point["val_P"]),
                xytext=(-22, 26), textcoords="offset points", ha="right", color=RUST,
                arrowprops={"arrowstyle": "-", "color": RUST, "shrinkB": 9})
    ax.margins(y=.16)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Trainable parameters", labelpad=12, color=INK)
    ax.legend(loc="lower left", frameon=False, ncol=3)
    save(fig, "params_vs_val_p.png")

    fig = chart("Minimum proven signed accumulator widths",
                "Each column gives the retained units in each prunable layer. Values are in bits.", 5.5)
    ax = fig.add_axes([.12, .19, .84, .59])
    ax.imshow(proven, cmap="Blues", vmin=proven.min()-1, vmax=proven.max()+.5, aspect="auto")
    ax.set_xticks(steps, widths)
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    for (y, x), bits in np.ndenumerate(proven):
        ax.text(x, y, str(bits), ha="center", va="center", weight="bold", size=13,
                color="white" if bits >= proven.mean() else INK)
    ax.get_xticklabels()[selected].set(color=RUST, weight="bold")
    ax.text(selected, -.18, "Selected", ha="center", transform=ax.get_xaxis_transform(), color=RUST)
    save(fig, "proven_width_vs_channels.png")

    fig = chart("Observed and proven prefix widths",
                "Validation observations include the bias. Proofs cover every prefix in the layer input box.", 6.2)
    axes = fig.subplots(1, len(NAMES), sharey=True)
    fig.subplots_adjust(left=.08, right=.97, bottom=.20, top=.73, wspace=.13)
    for i, (ax, name) in enumerate(zip(axes, NAMES)):
        style(ax)
        ax.set_title(name, color=INK, weight="bold", pad=10)
        ax.axvline(selected, color=RUST, ls=":", lw=1.6)
        ax.plot(steps, proven[i], "o-", color=INK, ms=5, label="Proven")
        ax.plot(steps, observed[i], "s--", color=TEAL, ms=4, label="Observed")
        ax.set_xticks(steps[::2])
        ax.set_yticks(range(int(observed.min()), int(proven.max())+1))
    axes[0].set_ylabel("Signed bits", color=INK)
    fig.text(.52, .092, "Pruning step", ha="center", color=INK)
    fig.legend(axes[0].lines, ["Selected step", "Proven", "Observed"],
               loc="lower center", ncol=3, frameon=False)
    save(fig, "observed_vs_proven.png")
    return files
