"""Rebuild the colorization report figures from saved CSVs, without PyTorch.

Run from the repository root with python -m src.evaluation.plot_colorization_losses.
"""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


RUNS = (
    ("colorization", "Original L1", "validation_loss"),
    ("colorization_l1_vs_mse/l1", "Matched L1", "validation_mae"),
    ("colorization_l1_vs_mse/mse", "Matched MSE", "validation_mae"),
)
TRAIN, VALID, INK = "#175B96", "#BB490A", "#172E45"


def load_run(folder, selection):
    """Verify the saved checkpoint against the criterion used by the trainer."""
    with (folder / "training_history.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [
            {key: float(row[key]) for key in {"train_loss", "validation_loss", selection}}
            | {"epoch": int(row["epoch"])}
            for row in csv.DictReader(f)
        ]
    if [row["epoch"] for row in rows] != list(range(1, 21)):
        raise ValueError(f"{folder} must contain epochs 1 through 20 in order")
    if any(not isfinite(v) or v < 0 for row in rows for v in row.values()):
        raise ValueError(f"Invalid loss or metric in {folder}")

    with (folder / "evaluation_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        metrics = {row["Metric"]: row["Value"] for row in csv.DictReader(f)}
    selected = min(rows, key=lambda row: row[selection])
    if selected["epoch"] != int(metrics["Best Checkpoint Epoch"]):
        raise ValueError(f"Checkpoint epoch disagrees with the history in {folder}")
    # The original run used L1 on [-1, 1]. Evaluation uses MAE on [0, 1].
    mae = selected.get("validation_mae", selected["validation_loss"] / 2)
    if not isclose(mae, float(metrics["MAE"]), abs_tol=1e-6):
        raise ValueError(f"Saved MAE disagrees with the history in {folder}")
    return rows, selected


def plot_run(ax, title, rows, selected):
    mse = title.endswith("MSE")
    epochs = [row["epoch"] for row in rows]
    best_loss = min(rows, key=lambda row: row["validation_loss"])
    ax.set_title(f"{title}   ·   epoch {selected['epoch']}", fontsize=13,
                 fontweight="bold", color=INK, pad=9)
    ax.axvline(selected["epoch"], color="#667787", linestyle=":", linewidth=1.4)
    ax.plot(epochs, [r["train_loss"] for r in rows], color=TRAIN, linewidth=2.2)
    ax.plot(epochs, [r["validation_loss"] for r in rows], color=VALID, linewidth=2.2)
    ax.scatter(selected["epoch"], selected["validation_loss"], s=72, marker="D",
               color=INK, edgecolors="white", linewidths=1, zorder=4)
    if best_loss["epoch"] != selected["epoch"]:
        ax.scatter(best_loss["epoch"], best_loss["validation_loss"], s=70,
                   facecolors="white", edgecolors=VALID, linewidths=2, zorder=4)
        ax.annotate(f"Min. loss (ep. {best_loss['epoch']})",
                    xy=(best_loss["epoch"], best_loss["validation_loss"]),
                    xytext=(13, 0.023), color=VALID, fontsize=11, ha="center",
                    arrowprops={"arrowstyle": "-", "color": VALID, "shrinkB": 6})
    ax.set_xlim(0.6, 20.8)
    ax.set_xticks(sorted({1, 5, 10, 15, 20, selected["epoch"]}))
    # Both L1 panels share a scale. Squared error needs a separate axis.
    ax.set_ylim((0.008, 0.029) if mse else (0.05, 0.115))
    ax.set_yticks([0.010, 0.015, 0.020, 0.025] if mse else [0.05, 0.07, 0.09, 0.11])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f" if mse else "%.2f"))
    ax.set_xlabel("Epoch", fontsize=12, color=INK)
    ax.tick_params(labelsize=11, colors=INK, length=0, pad=5)
    ax.grid(axis="y", color="#DCE4EB", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A5B5C3")


def save_figure(runs, path):
    combined = len(runs) > 1
    fig, axes = plt.subplots(1, len(runs), figsize=(12.6, 4.2) if combined else (7.2, 4.6),
                             squeeze=False)
    for ax, (title, rows, selected) in zip(axes[0], runs):
        plot_run(ax, title, rows, selected)
    axes[0, 0].set_ylabel("Loss", fontsize=12, color=INK)
    fig.legend(handles=[
        Line2D([], [], color=TRAIN, lw=2.5, label="Training"),
        Line2D([], [], color=VALID, lw=2.5, label="Validation"),
        Line2D([], [], marker="D", color=INK, linestyle="none", label="Selected checkpoint"),
    ], loc="upper center", ncol=3, frameon=False, fontsize=12, labelcolor=INK)
    fig.subplots_adjust(left=0.065 if combined else 0.14, right=0.985, bottom=0.16,
                        top=0.77, wspace=0.26)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/colorization_l1_vs_mse"))
    args = parser.parse_args()
    runs = []
    for folder, title, criterion in RUNS:
        rows, selected = load_run(Path("outputs") / folder, criterion)
        runs.append((title, rows, selected))
        print(f"{title}: epoch {selected['epoch']} by {criterion} = {selected[criterion]:.6f}")
    for run, name in zip(runs, ("original_l1", "matched_l1", "matched_mse")):
        save_figure([run], args.output_dir / f"{name}_loss.png")
    save_figure(runs, args.output_dir / "colorization_loss_curves.png")
    print(f"Saved four figures to {args.output_dir}")


if __name__ == "__main__":
    main()
