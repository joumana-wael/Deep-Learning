"""Evaluate CUB bird image captioning with multiple references."""

import argparse
import csv
import json
import time

from pathlib import Path

import torch

from datasets import load_dataset
from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer
from tqdm import tqdm

from src.data.captions import preprocess_description
from src.data.transforms import build_classification_transform
from src.data.vocabulary import tokenize
from src.models.transfer_cnn import IMAGENET_MEAN, IMAGENET_STD
from src.data.caption_loaders import build_caption_dataloaders

from src.inference.captioning import (
    load_captioning_model,
    resolve_device,
    decode_features
)


def compute_metrics(predictions, references):

    if not predictions:
        raise ValueError("No generated captions to evaluate.")

    if len(predictions) != len(references):
        raise ValueError(
            "Prediction and reference counts must match."
        )

    hypothesis_tokens = [
        caption.lower().split()
        for caption in predictions
    ]

    reference_tokens = [
        [caption.lower().split() for caption in group]
        for group in references
    ]

    metrics = {}

    for n in range(1, 5):

        weights = tuple([1.0 / n] * n)

        metrics[f"bleu{n}"] = float(
            corpus_bleu(
                reference_tokens,
                hypothesis_tokens,
                weights=weights
            )
        )

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    rouge_scores = []

    for prediction, group in zip(predictions, references):

        scores = [
            scorer.score(reference, prediction)["rougeL"].fmeasure
            for reference in group
        ]

        rouge_scores.append(max(scores, default=0.0))

    metrics["rouge_l"] = (
        sum(rouge_scores) / len(rouge_scores)
    )

    metrics["average_caption_length"] = (
        sum(map(len, hypothesis_tokens))
        / len(hypothesis_tokens)
    )

    metrics["num_images"] = len(predictions)

    return metrics


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_test_loader(batch_size):
    dataset = load_dataset("Multimodal-Fatima/CUB_test", split="test")
    dataset = dataset.select_columns(["image", "description", "file_name"])
    transform = build_classification_transform(
        training=False, mean=IMAGENET_MEAN, std=IMAGENET_STD
    )

    def collate(rows):
        references = []
        for row in rows:
            captions = preprocess_description(row["description"])["captions"]
            valid = [caption for caption in captions if tokenize(caption)]
            if not valid:
                raise ValueError(f"Missing references for {row['file_name']}")
            references.append(valid)
        return {
            "images": torch.stack([transform(row["image"].convert("RGB")) for row in rows]),
            "file_names": [row["file_name"] for row in rows],
            "references": references,
        }

    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=collate)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        default=None
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["greedy", "beam3", "beam5"],
        default=None
    )

    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    if args.methods is None:
        args.methods = ["beam3"] if args.split == "test" else ["greedy", "beam3", "beam5"]
    return args


@torch.inference_mode()
def main():

    args = parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("Evaluation limit must be positive.")

    device = resolve_device(args.device)

    output_dir = Path(args.output_dir or "outputs/captioning")
    if args.split == "test":
        output_dir /= "test" if args.limit is None else "test_preview"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("BIRD IMAGE CAPTIONING EVALUATION")
    print("=" * 60)

    print("Device:", device)

    encoder, decoder, vocabulary, checkpoint = (
        load_captioning_model(args.checkpoint, device)
    )

    config = checkpoint.get("config", {})

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["best_validation_loss"])

    max_length = config.get("max_caption_length", 30)

    if args.split == "test":
        loader = build_test_loader(args.batch_size)
    else:
        dataset = load_dataset(
            config.get(
                "dataset_name",
                "Multimodal-Fatima/CUB_train"
            ),
            split="train"
        )

        loaders = build_caption_dataloaders(
            source_dataset=dataset,
            vocabulary=vocabulary,
            split_csv=config.get(
                "split_csv",
                "data/splits/cub_classification_split.csv"
            ),
            captions_path=config.get(
                "captions_path",
                "data/processed/captions_official_train.jsonl"
            ),
            batch_size=args.batch_size,
            max_length=max_length,
            num_workers=0,
            seed=config.get("seed", 42)
        )

        loader = loaders["validation_generation"]

    configurations = {
        "greedy": ("greedy", 1),
        "beam3": ("beam", 3),
        "beam5": ("beam", 5)
    }

    methods = list(dict.fromkeys(args.methods))

    predictions = {
        name: [] for name in methods
    }

    durations = {
        name: 0.0 for name in methods
    }

    references = []
    file_names = []

    for batch in tqdm(loader, desc="Evaluating captions"):

        remaining = (
            args.limit - len(file_names)
            if args.limit is not None
            else len(batch["file_names"])
        )

        if remaining <= 0:
            break

        images = batch["images"][:remaining].to(device)

        current_names = batch["file_names"][:remaining]

        current_references = batch["references"][:remaining]

        # Extract image features once for all decoding methods.
        features = encoder.extract_features(images)

        for name in methods:

            method, beam_size = configurations[name]

            synchronize(device)
            start = time.perf_counter()

            captions = decode_features(
                decoder,
                features,
                vocabulary,
                method=method,
                beam_size=beam_size,
                max_length=max_length,
                length_penalty=0.7
            )

            synchronize(device)

            durations[name] += time.perf_counter() - start

            predictions[name].extend(captions)

        references.extend(current_references)
        file_names.extend(current_names)

    assert len(set(file_names)) == len(file_names), (
        "Caption generation must contain one entry per image."
    )

    if args.limit is None:

        expected = 5794 if args.split == "test" else 1200
        assert len(file_names) == expected, (
            f"Expected {expected} images, received {len(file_names)}"
        )

    comparison = []

    for name in methods:

        scores = compute_metrics(
            predictions[name],
            references
        )

        scores["method"] = name

        scores["beam_size"] = configurations[name][1]

        scores["average_decoding_time_ms"] = (
            durations[name] / len(file_names) * 1000
        )

        comparison.append(scores)

        print("\n" + name.upper())

        for key, value in scores.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    best = max(comparison, key=lambda row: row["bleu4"])

    metrics = {
        "model": "ResNet50-LSTM",
        "split": args.split,
        "checkpoint_epoch": checkpoint["epoch"],
        "best_method": best["method"],
        "bleu1": best["bleu1"],
        "bleu2": best["bleu2"],
        "bleu3": best["bleu3"],
        "bleu4": best["bleu4"],
        "rouge_l": best["rouge_l"],
        "num_images": len(file_names),
        "experiments": comparison
    }

    with open(
        output_dir / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(metrics, f, indent=4)

    with open(
        output_dir / "generation_comparison.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(comparison[0].keys())
        )

        writer.writeheader()
        writer.writerows(comparison)

    with open(
        output_dir / "generated_captions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_name",
                *methods,
                "references"
            ]
        )

        writer.writeheader()

        for i, name in enumerate(file_names):

            row = {
                "file_name": name,
                "references": json.dumps(
                    references[i],
                    ensure_ascii=False
                )
            }

            for method in methods:
                row[method] = predictions[method][i]

            writer.writerow(row)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("Images evaluated:", len(file_names))
    print("Best method by BLEU-4:", best["method"])
    print("Results saved to:", output_dir.resolve())
    print("=" * 60)


if __name__ == "__main__":
    main()
