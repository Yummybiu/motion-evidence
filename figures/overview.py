"""Render the two independent development experiments for the repository page."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from motion_evidence.audit import DATA, control_summary, forecast_table, summarize

INK = "#172D43"
MUTED = "#475D70"
TEAL = "#00766C"
BLUE = "#415EB1"
LINE = "#D7E0E9"


def panel(ax, names, xy, labels, ticks, lim, caption):
    rows = np.arange(len(names))[::-1]
    ax.set_yticks(rows, names)
    ax.set_ylim(-.56, len(names) - .44)
    ax.set_xticks(ticks)
    ax.set_xlim(*lim)
    ax.tick_params(length=0, labelsize=11, pad=8, colors=MUTED)
    ax.tick_params(axis="y", labelsize=12, colors=INK)
    ax.grid(axis="x", color=LINE, linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(LINE)
    for i, (label, color, marker) in enumerate(zip(labels, [TEAL, BLUE], ["o", "D"])):
        ax.scatter(xy[i], rows + (.105 if i == 0 else -.105), s=60 if i == 0 else 46,
                   c=color, marker=marker, label=label, zorder=4, linewidths=.6, edgecolors="white")
    ax.legend(loc="lower left", bbox_to_anchor=(-.045, 1.04), ncols=2, labelcolor=INK,
              columnspacing=1.15, handletextpad=.25, frameon=False, fontsize=11, borderpad=0)
    ax.set_xlabel(caption, fontsize=11, color=MUTED, labelpad=9)


def main():
    qa = json.loads((DATA / "qa.json").read_text(encoding="utf-8"))
    names = ["zero", "swapped", "reversed", "static", "train_mean"]
    scores = []
    for run in qa["runs"]:
        tv = {name: value for name, value, _, _ in control_summary(run, qa["n"][0])}
        scores.append([tv[k] for k in names])
    _, means = summarize(forecast_table().sum(axis=2))
    with mpl.rc_context({"font.family": "DejaVu Sans", "figure.facecolor": "white"}):
        fig = plt.figure(figsize=(12.8, 4.92), dpi=160)
        for x, title, sub in [
            (.025, "Video QA   /   Pose interventions", "13 body questions  ·  MotionBench DEV subset"),
            (.532, "Forecasting   /   Upper limbs", "306 clips  ·  SoMoF 2D development split"),
        ]:
            fig.text(x, .895, title, fontweight="bold", color=INK, fontsize=17)
            fig.text(x, .827, sub, color=MUTED, fontsize=12)
        fig.add_artist(mpl.lines.Line2D([.503, .503], [.08, .93], color=LINE, linewidth=.9))
        panel(fig.add_axes([.143, .206, .325, .476]),
              ["Zero tokens", "Other clip", "Reversed", "Static", "Train mean"], scores,
              ["Seed A", "Seed B"], [0, .025, .05, .075, .1], (0, .107),
              "Mean total variation from observed pose")
        panel(fig.add_axes([.675, .206, .293, .476]),
              ["Original E2D", "Anchored E2D", "Hold last", "DeRPoF"], means,
              ["80 ms", "160 ms"], [0, 20, 40, 60], (0, 71), "Mean joint error (px)  ·  lower is better")
        fig.savefig(Path(__file__).with_name("overview.png"), facecolor="white",
                    metadata={"Title": "Video QA controls and 2D forecast accuracy",
                              "Description": "Source tables: data/qa.json and data/forecast.csv"})
        plt.close(fig)


if __name__ == "__main__":
    main()
