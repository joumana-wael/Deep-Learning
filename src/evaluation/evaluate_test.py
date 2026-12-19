"""Evaluate trained classifiers on the official CUB-200-2011 test set.

Training and model selection only ever used the official training set (split
into train and validation by data/splits/cub_classification_split.csv). This
script scores the final checkpoints once on the 5,794 held-out test images
(Multimodal-Fatima/CUB_test), with the same preprocessing as validation.

    python -m src.evaluation.evaluate_test \
        --run finetune=outputs/transfer_resnet50_finetune \
        --run partial=outputs/transfer_resnet50_partial \
        --run frozen=outputs/transfer_resnet50_frozen

Writes outputs/test_evaluation/test_results.csv and .md, and test_metrics.json
in each run folder. --split validation re-scores the shared validation split
instead, to check that the pipeline reproduces the reported numbers.
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import build_classification_transform
from src.training.compare_models import evaluate, load_run_model, parse_runs

TEST_DATASET = "Multimodal-Fatima/CUB_test"
TRAIN_DATASET = "Multimodal-Fatima/CUB_train"


class HFImageDataset(Dataset):
    """(image tensor, label) pairs from a Hugging Face CUB split."""

    def __init__(self, source, transform, indices=None):
        self.source = source
        self.transform = transform
        self.indices = list(range(len(source))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.source[self.indices[index]]
        return self.transform(row["image"]), row["label"]


def load_split(split, split_csv):
    """Return (source dataset, row indices, class names) for 'test' or 'validation'."""
    from datasets import load_dataset

    train = load_dataset(TRAIN_DATASET, split="train")
    class_names = list(train.features["label"].names)

    if split == "validation":
        wanted = set()
        with Path(split_csv).open(newline="", encoding="utf-8") as file:
            wanted = {row["file_name"] for row in csv.DictReader(file) if row["split"] == "validation"}
        indices = [i for i, name in enumerate(train["file_name"]) if name in wanted]
        if len(indices) != len(wanted):
            raise ValueError("Validation split CSV does not match the training dataset.")
        return train, indices, class_names

    test = load_dataset(TEST_DATASET, split="test")
    if list(test.features["label"].names) != class_names:
        raise ValueError("Test and training sets use different class orders.")
    overlap = set(test["file_name"]) & set(train["file_name"])
    if overlap:
        raise ValueError(f"{len(overlap)} test images also appear in the training set.")
    return test, None, class_names


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_markdown(rows, split, count, path):
    lines = [
        f"# Classification results on the {'official CUB-200-2011 test set' if split == 'test' else 'shared validation split'}",
        "",
        f"{count:,} images. Each checkpoint was selected on the validation split and is scored here once.",
        "",
        "| Model | Top-1 acc | Top-5 acc | Macro F1 | Validation top-1 | Change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        val = row.get("validation_top1")
        change = f"{row['top1'] - val:+.2f}" if val is not None else "-"
        val_text = f"{val:.2f}%" if val is not None else "-"
        lines.append(f"| {row['name']} | {row['top1']:.2f}% | {row['top5']:.2f}% | {row['macro_f1']:.2f}% | {val_text} | {change} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, help="name=run_dir (repeatable)")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/cub_classification_split.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/test_evaluation"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--limit", type=int, help="Score only the first N images (quick check).")
    args = parser.parse_args()

    device = pick_device(args.device)
    source, indices, class_names = load_split(args.split, args.split_csv)
    if indices is None:
        indices = list(range(len(source)))
    if args.limit:
        indices = indices[: args.limit]
    print(f"Scoring {len(indices):,} {args.split} images on {device}")

    rows = []
    for name, run_dir in parse_runs(args.run).items():
        run_dir = Path(run_dir)
        model, mean, std, kind = load_run_model(run_dir, device)
        transform = build_classification_transform(training=False, mean=mean, std=std)
        loader = DataLoader(HFImageDataset(source, transform, indices), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
        scores = evaluate(model, loader, len(class_names), device)
        row = {"name": name, "run_dir": str(run_dir), "kind": kind, "split": args.split, "images": len(indices),
               "top1": scores["val_top1"], "top5": scores["val_top5"], "macro_f1": scores["val_macro_f1"]}

        summary = run_dir / "run_summary.json"
        if summary.is_file():
            row["validation_top1"] = json.loads(summary.read_text(encoding="utf-8")).get("best_val_accuracy")
        print(f"{name}: top-1 {row['top1']:.2f}%  top-5 {row['top5']:.2f}%  macro F1 {row['macro_f1']:.2f}%")
        rows.append(row)

        if args.split == "test" and not args.limit:
            (run_dir / "test_metrics.json").write_text(json.dumps(
                {"dataset": TEST_DATASET, "split": "official test", **row}, indent=2) + "\n", encoding="utf-8")
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    if args.limit:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "test_results" if args.split == "test" else "validation_check"
    with (args.output_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["name", "split", "images", "top1", "top5", "macro_f1",
                                                  "validation_top1", "kind", "run_dir"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, args.split, len(indices), args.output_dir / f"{stem}.md")
    print(f"Wrote {args.output_dir / (stem + '.md')}")


if __name__ == "__main__":
    main()
