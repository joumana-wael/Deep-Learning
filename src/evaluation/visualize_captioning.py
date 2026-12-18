"""Visualization of captioning experimental results."""

import csv
import json
import textwrap

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from datasets import load_dataset
from rouge_score import rouge_scorer


ROOT = Path("outputs/captioning")
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", name)


def main():

    # Training loss curves

    history = read_csv(ROOT / "training_history.csv")

    epochs = [int(r["epoch"]) for r in history]

    train = [float(r["train_loss"]) for r in history]

    val = [float(r["validation_loss"]) for r in history]

    best = val.index(min(val))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        epochs, train,
        marker="o",
        label="Training Loss"
    )

    ax.plot(
        epochs, val,
        marker="s",
        label="Validation Loss"
    )

    ax.axvline(
        epochs[best],
        linestyle="--",
        label=f"Best Epoch: {epochs[best]}"
    )

    ax.scatter(epochs[best], val[best], s=90)

    ax.annotate(
        f"Best loss: {val[best]:.4f}",
        (epochs[best], val[best]),
        xytext=(10, 20),
        textcoords="offset points"
    )

    ax.set_title("ResNet-50 + LSTM Training Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    save(fig, "training_curves.png")

    # Load evaluation results

    with open(
        ROOT / "evaluation_metrics.json",
        encoding="utf-8"
    ) as f:
        metrics = json.load(f)

    experiments = metrics["experiments"]

    labels = {
        "greedy": "Greedy",
        "beam3": "Beam 3",
        "beam5": "Beam 5"
    }

    names = [
        labels[r["method"]]
        for r in experiments
    ]

    # BLEU comparison

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(4)
    width = 0.24

    for i, row in enumerate(experiments):

        scores = [
            row[f"bleu{n}"] * 100
            for n in range(1, 5)
        ]

        bars = ax.bar(
            x + (i - (len(experiments)-1)/2) * width,
            scores,
            width,
            label=names[i]
        )

        ax.bar_label(bars, fmt="%.1f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Caption Generation: BLEU Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save(fig, "bleu_comparison.png")

    # Other comparison charts

    def chart(key, title, ylabel, filename, scale=1):

        values = [
            row[key] * scale
            for row in experiments
        ]

        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(names, values)

        ax.bar_label(bars, fmt="%.2f", padding=5)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        save(fig, filename)

    chart(
        "rouge_l",
        "ROUGE-L Comparison",
        "ROUGE-L (%)",
        "rouge_comparison.png",
        100
    )

    chart(
        "average_decoding_time_ms",
        "Decoding Time Comparison",
        "Milliseconds per Image",
        "decoding_time_comparison.png"
    )

    chart(
        "average_caption_length",
        "Caption Length Comparison",
        "Number of Words",
        "caption_length_comparison.png"
    )

    # Qualitative predictions

    predictions = read_csv(
        ROOT / "generated_captions.csv"
    )

    split = read_csv(
        "data/splits/cub_classification_split.csv"
    )

    indices = {
        r["file_name"]: int(r["row_index"])
        for r in split
        if r["split"] == "validation"
    }

    dataset = load_dataset(
        "Multimodal-Fatima/CUB_train",
        split="train"
    )

    method = metrics["best_method"]

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    for row in predictions:

        refs = json.loads(row["references"])

        row["closest_reference"] = max(
            refs,
            key=lambda ref: scorer.score(
                ref, row[method]
            )["rougeL"].fmeasure
        )

        row["score"] = scorer.score(
            row["closest_reference"],
            row[method]
        )["rougeL"].fmeasure

    ordered = sorted(
        predictions,
        key=lambda r: r["score"]
    )

    positions = [
        10,
        40,
        len(ordered)//2 - 10,
        len(ordered)//2 + 10,
        len(ordered)-40,
        len(ordered)-10
    ]

    samples = [ordered[i] for i in positions]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(16, 18)
    )

    for i, (ax, row) in enumerate(
        zip(axes.flat, samples)
    ):

        image = dataset[
            indices[row["file_name"]]
        ]["image"].convert("RGB")

        ax.imshow(image)
        ax.axis("off")

        category = (
            "Weak" if i < 2
            else "Typical" if i < 4
            else "Strong"
        )

        caption = (
            f"{category} Example | ROUGE-L: "
            f"{row['score']:.3f}\n\n"
            + textwrap.fill(
                "Greedy: " + row["greedy"], 65
            )
            + "\n"
            + textwrap.fill(
                "Beam 3: " + row["beam3"], 65
            )
            + "\n"
            + textwrap.fill(
                "Reference: " + row["closest_reference"], 65
            )
        )

        ax.set_title(caption, fontsize=10, loc="left")

    fig.suptitle(
        "Qualitative Bird Captioning Results",
        fontsize=18
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    save(fig, "sample_predictions.png")

    print("\nALL VISUALIZATIONS COMPLETED!")


if __name__ == "__main__":
    main()
