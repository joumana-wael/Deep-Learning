"""Train an LSTM image captioning model using a frozen ResNet-50 encoder."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.data.vocabulary import Vocabulary
from src.data.caption_loaders import build_caption_dataloaders
from src.models.caption_decoder import CaptionDecoder
from src.models.transfer_cnn import load_transfer_model


ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "encoder_dir": "outputs/transfer_resnet50_finetune",
    "freeze_encoder": True,
    "decoder": "lstm",
    "embed_dim": 256,
    "hidden_dim": 512,
    "min_word_freq": 5,
    "max_caption_length": 30,
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 0.0004,
    "seed": 42,
    "output_dir": "outputs/captioning",
    "num_workers": 0,
    "dropout": 0.1,
    "dataset_name": "Multimodal-Fatima/CUB_train",
    "split_csv": "data/splits/cub_classification_split.csv",
    "captions_path": "data/processed/captions_official_train.jsonl",
    "vocab_path": "data/processed/vocabulary.json",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the CUB image captioning model."
    )

    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--encoder-dir", type=str)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-workers", type=int)

    args = parser.parse_args()

    settings = dict(DEFAULTS)

    if args.config:
        with open(args.config, encoding="utf-8") as file:
            settings.update(yaml.safe_load(file) or {})

    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "output_dir": args.output_dir,
        "encoder_dir": args.encoder_dir,
        "seed": args.seed,
        "num_workers": args.num_workers,
    }

    for key, value in overrides.items():
        if value is not None:
            settings[key] = value

    return settings


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeatureCache:
    """Cache frozen encoder features by image filename."""

    def __init__(self, encoder, device):
        self.encoder = encoder
        self.device = device
        self.cache = {}

    @torch.no_grad()
    def get(self, images, filenames):
        first_indices = {}

        for index, filename in enumerate(filenames):
            if filename not in first_indices:
                first_indices[filename] = index

        missing = [
            name for name in first_indices
            if name not in self.cache
        ]

        if missing:
            indices = [
                first_indices[name] for name in missing
            ]

            indices = torch.tensor(
                indices,
                dtype=torch.long,
                device=images.device
            )

            unique_images = images.index_select(
                0, indices
            ).to(self.device)

            features = self.encoder.extract_features(
                unique_images
            )

            for name, feature in zip(missing, features):
                self.cache[name] = feature.detach().cpu()

        batch_features = torch.stack([
            self.cache[name] for name in filenames
        ])

        return batch_features.to(
            self.device,
            non_blocking=True
        )


def run_epoch(
    decoder,
    loader,
    feature_cache,
    criterion,
    device,
    optimizer=None
):
    training = optimizer is not None

    decoder.train(training)

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        images = batch["images"]
        captions = batch["captions"]
        filenames = batch["file_names"]

        features = feature_cache.get(
            images, filenames
        )

        captions = captions.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            logits = decoder(features, captions)

            targets = captions[:, 1:]

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    decoder.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

        valid_tokens = (
            targets != decoder.pad_idx
        ).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid caption tokens found.")

    return total_loss / total_tokens


def save_training_history(history, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "validation_loss",
                "learning_rate",
                "elapsed_seconds"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


def main():
    settings = parse_args()

    set_seed(settings["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("BIRD IMAGE CAPTIONING - RESNET50 + LSTM")
    print("=" * 60)

    print("Device:", device)

    for key, value in settings.items():
        print(f"{key}: {value}")

    if settings["decoder"].lower() != "lstm":
        raise ValueError("Only the LSTM decoder is implemented.")

    if not settings["freeze_encoder"]:
        raise ValueError(
            "The current training pipeline requires a frozen encoder."
        )

    encoder_dir = resolve_path(settings["encoder_dir"])
    output_dir = resolve_path(settings["output_dir"])

    checkpoint_path = encoder_dir / "best_model.pth"
    encoder_config = encoder_dir / "model_config.json"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"ResNet-50 checkpoint is missing: {checkpoint_path}\n"
            "Obtain the Phase 1 best_model.pth before training."
        )

    if not encoder_config.is_file():
        raise FileNotFoundError(
            f"Encoder configuration is missing: {encoder_config}"
        )

    vocab_path = resolve_path(settings["vocab_path"])

    if not vocab_path.is_file():
        raise FileNotFoundError(
            "Vocabulary not found. Run:\n"
            "python -m src.data.build_vocabulary"
        )

    vocab = Vocabulary.load(vocab_path)

    if vocab.min_freq != settings["min_word_freq"]:
        raise ValueError(
            "Vocabulary min_freq does not match captioning config."
        )

    print("\nLoading pretrained ResNet-50...")

    encoder, encoder_settings = load_transfer_model(
        encoder_dir,
        device=device
    )

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    encoder.eval()

    feature_dim = encoder.extract_features(
        torch.zeros(1, 3, 224, 224, device=device)
    ).shape[1]

    print("Encoder feature dimension:", feature_dim)
    print("Encoder frozen successfully.")

    print("\nLoading CUB dataset...")

    source = load_dataset(
        settings["dataset_name"],
        split="train"
    )

    loaders = build_caption_dataloaders(
        source_dataset=source,
        vocabulary=vocab,
        split_csv=str(resolve_path(settings["split_csv"])),
        captions_path=str(resolve_path(settings["captions_path"])),
        batch_size=settings["batch_size"],
        max_length=settings["max_caption_length"],
        num_workers=settings["num_workers"],
        seed=settings["seed"]
    )

    train_loader = loaders["train"]
    val_loader = loaders["validation_loss"]

    print("\nTraining samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    print("\nInitializing LSTM decoder...")

    decoder = CaptionDecoder(
        vocab_size=len(vocab),
        feature_dim=feature_dim,
        embed_dim=settings["embed_dim"],
        hidden_dim=settings["hidden_dim"],
        pad_idx=vocab.pad_idx,
        dropout=settings["dropout"]
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_idx
    )

    optimizer = Adam(
        decoder.parameters(),
        lr=settings["learning_rate"]
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    train_cache = FeatureCache(encoder, device)
    val_cache = FeatureCache(encoder, device)

    output_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint = (
        output_dir / "best_caption_model.pth"
    )

    vocab.save(output_dir / "vocab.json")

    history = []
    best_val_loss = float("inf")

    print("\nStarting training...\n")

    for epoch in range(1, settings["epochs"] + 1):

        start_time = time.perf_counter()

        train_loss = run_epoch(
            decoder=decoder,
            loader=train_loader,
            feature_cache=train_cache,
            criterion=criterion,
            device=device,
            optimizer=optimizer
        )

        val_loss = run_epoch(
            decoder=decoder,
            loader=val_loader,
            feature_cache=val_cache,
            criterion=criterion,
            device=device
        )

        scheduler.step(val_loss)

        elapsed = time.perf_counter() - start_time

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch}/{settings['epochs']}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"LR: {current_lr:.6f} "
            f"Time: {elapsed:.2f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": current_lr,
            "elapsed_seconds": elapsed
        })

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "decoder_state_dict": decoder.state_dict(),
                "decoder_config": {
                    "vocab_size": len(vocab),
                    "feature_dim": feature_dim,
                    "embed_dim": settings["embed_dim"],
                    "hidden_dim": settings["hidden_dim"],
                    "pad_idx": vocab.pad_idx,
                    "dropout": settings["dropout"]
                },
                "encoder_dir": str(encoder_dir),
                "epoch": epoch,
                "best_validation_loss": best_val_loss,
                "config": settings
            }, best_checkpoint)

            print("  Best model checkpoint saved!")

        save_training_history(
            history,
            output_dir / "training_history.csv"
        )

    model_config = {
        "model": "ResNet-50 + LSTM",
        "encoder_dir": str(encoder_dir),
        "decoder": "lstm",
        "vocab_size": len(vocab),
        "feature_dim": feature_dim,
        "embed_dim": settings["embed_dim"],
        "hidden_dim": settings["hidden_dim"],
        "max_caption_length": settings["max_caption_length"],
        "best_validation_loss": best_val_loss
    }

    with (output_dir / "model_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(model_config, file, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print("Best validation loss:", best_val_loss)
    print("Best checkpoint:", best_checkpoint)
    print("Vocabulary:", output_dir / "vocab.json")
    print("History:", output_dir / "training_history.csv")


if __name__ == "__main__":
    main()
