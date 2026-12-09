"""Regenerate report figures from explicitly sourced, rounded Run 1 summaries.

Run from any directory: python /path/to/repo/scripts/plot_report_figures.py
No training, checkpoint loading, or synthetic evaluation data is involved.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#2463A6", "#C27024", "#168576"]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty input: {path}")
    return rows


def number(value: str, low: float, high: float) -> float:
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"Expected a finite number in [{low}, {high}], got {value}")
    return result


def save(fig, output: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        target = output / f"{name}.{extension}"
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
        print(target)
    plt.close(fig)


def learning_curve(data: Path, output: Path) -> None:
    rows = read_rows(data / "run1_learning_summary.csv")
    seeds = sorted({row["seed"] for row in rows})
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for i, seed in enumerate(seeds):
        series = sorted((int(row["iteration"]), number(row["mean_placement"], 1, 8))
                        for row in rows if row["seed"] == seed)
        iterations = [point[0] for point in series]
        if min(iterations) < 0 or len(set(iterations)) != len(iterations):
            raise ValueError(f"Invalid or duplicate iterations for {seed}")
        ax.plot(*zip(*series), color=COLORS[i % len(COLORS)], marker="o",
                markersize=4, linewidth=1.8, label=seed)
    ax.set(title="Run 1: reported learning-curve points",
           xlabel="Training iteration", ylabel="Mean placement (lower is better)",
           ylim=(0.8, 8.1), yticks=range(1, 9))
    ax.grid(axis="y", color="#E1E6EB")
    ax.set_axisbelow(True)
    ax.legend(title="Training seed", frameon=False)
    fig.text(0.10, 0.015,
             "200 games/checkpoint; sampled actions vs 7 copies of s0 at iteration 1000.\n"
             "Rounded EXPERIMENTS.md summaries; s1/s2 unavailable. Lines connect reported points only.",
             fontsize=8, color="#485363")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, output, "run1_learning_curves")


def tournament(data: Path, output: Path) -> None:
    rows = read_rows(data / "run1_tournament_summary.csv")
    names = [row["checkpoint"] for row in rows]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Tournament requires unique checkpoint labels and at least two rows")
    matrix = [[number(row[name], 1, 8) for name in names] for row in rows]
    fig, ax = plt.subplots(figsize=(7.6, 5.7))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=1, vmax=8)
    ax.set(xticks=range(len(names)), xticklabels=names,
           yticks=range(len(names)), yticklabels=names,
           xlabel="Opponent checkpoint (7 copies)", ylabel="Learner checkpoint",
           title="Run 1: tournament at iteration 5000")
    for i, values in enumerate(matrix):
        for j, value in enumerate(values):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if value >= 5 else "#132638", fontsize=11)
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#D06B16", linewidth=2))
    fig.colorbar(im, ax=ax, label="Mean placement (lower is better)", shrink=0.82)
    fig.text(0.10, 0.015,
             "100 games/cell; sampled actions; rounded EXPERIMENTS.md summaries.\n"
             "Orange outlines: self-match checks. Fixed learner seat; possible seat bias remains unresolved.",
             fontsize=8, color="#485363")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, output, "run1_tournament_heatmap")


def action_share(data: Path, output: Path) -> None:
    rows = read_rows(data / "run1_action_summary.csv")
    labels = [row["action"] for row in rows]
    counts = [number(row["mean_actions_per_game"], 0, float("inf")) for row in rows]
    total = sum(counts)
    if total <= 0:
        raise ValueError("Action counts must have a positive sum")
    shares = [100 * count / total for count in counts]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(labels, shares, color=["#C27024" if name in ("Move minion", "Freeze")
                                   else "#2463A6" for name in labels])
    ax.invert_yaxis()
    ax.set(xlim=(0, 104), xlabel="Share of decisions (%)",
           title="Run 1: action mix of s0 at iteration 1000")
    for i, share in enumerate(shares):
        ax.text(share + 1.2, i, f"{share:.1f}%", va="center", fontsize=9)
    ax.grid(axis="x", color="#E1E6EB")
    ax.set_axisbelow(True)
    padding = sum(share for label, share in zip(labels, shares)
                  if label in ("Move minion", "Freeze"))
    fig.text(0.10, 0.015,
             f"10 games; greedy actions. Move + freeze = {padding:.1f}% of rounded mean counts.\n"
             "Source: EXPERIMENTS.md. Category share does not identify which individual actions were useful.",
             fontsize=8, color="#485363")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, output, "run1_action_share")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "report_figures" / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report_figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    learning_curve(args.data_dir, args.output_dir)
    tournament(args.data_dir, args.output_dir)
    action_share(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
