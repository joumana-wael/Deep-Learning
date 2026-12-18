"""Build the caption vocabulary using the saved training split."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from src.data.vocabulary import Vocabulary, tokenize


ROOT = Path(__file__).resolve().parents[2]

SPLIT_PATH = ROOT / "data/splits/cub_classification_split.csv"

CAPTIONS_PATH = ROOT / "data/processed/captions_official_train.jsonl"

OUTPUT_PATH = ROOT / "data/processed/vocabulary.json"


def load_training_captions():

    train_filenames = set()

    with SPLIT_PATH.open(
        encoding="utf-8",
        newline=""
    ) as file:

        for row in csv.DictReader(file):

            if row["split"] == "train":
                train_filenames.add(row["file_name"])

    captions = []
    matched_filenames = set()

    with CAPTIONS_PATH.open(encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            filename = record["file_name"]

            if filename in train_filenames:

                matched_filenames.add(filename)

                captions.extend(
                    caption
                    for caption in record["captions"]
                    if isinstance(caption, str)
                    and tokenize(caption)
                )

    missing = train_filenames - matched_filenames

    if missing:
        raise ValueError(
            f"Missing caption records for {len(missing)} images."
        )

    if not captions:
        raise ValueError("No training captions found.")

    return captions, matched_filenames


def main(output_path=OUTPUT_PATH):
    if output_path != OUTPUT_PATH and output_path.exists():
        raise FileExistsError(f"Keep the trained vocabulary intact. Choose a new path: {output_path}")


    print("Loading training captions...")

    captions, filenames = load_training_captions()

    print("Training images:", len(filenames))
    print("Training captions:", len(captions))

    print("\nBuilding vocabulary...")

    vocab = Vocabulary(min_freq=5)
    vocab.build(captions)

    lengths = [
        len(tokenize(caption))
        for caption in captions
    ]

    total_tokens = sum(lengths)

    unknown_tokens = sum(
        word not in vocab.word2idx
        for caption in captions
        for word in tokenize(caption)
    )

    print("\n--- Vocabulary Statistics ---")
    print("Vocabulary size:", len(vocab))
    print("Minimum caption length:", min(lengths))
    print("Maximum caption length:", max(lengths))
    print("Average caption length:", round(mean(lengths), 2))
    print("Total word tokens:", total_tokens)
    print("Unknown word tokens:", unknown_tokens)
    print(
        "Unknown token percentage:",
        round(100 * unknown_tokens / total_tokens, 2)
    )

    print("\n--- Example ---")

    example = captions[0]
    encoded = vocab.encode(example)

    print("Original:", example)
    print("Encoded:", encoded)
    print("Decoded:", vocab.decode(encoded))

    vocab.save(output_path)

    loaded_vocab = Vocabulary.load(output_path)

    assert loaded_vocab.word2idx == vocab.word2idx
    assert loaded_vocab.encode(example) == encoded

    print("\nVocabulary saved to:", output_path)
    print("Vocabulary save/load test passed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    main(parser.parse_args().output)
