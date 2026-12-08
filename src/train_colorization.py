
import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset

from src.models.colorization import load_colorization_model
from src.models.colorization_dataset import CUBColorizationDataset


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0

    for grayscale, rgb in loader:
        grayscale = grayscale.to(device)
        rgb = rgb.to(device)

        optimizer.zero_grad()

        predictions = model(grayscale)
        loss = criterion(predictions, rgb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * grayscale.size(0)

    return total_loss / len(loader.dataset)


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for grayscale, rgb in loader:
            grayscale = grayscale.to(device)
            rgb = rgb.to(device)

            predictions = model(grayscale)
            loss = criterion(predictions, rgb)

            total_loss += loss.item() * grayscale.size(0)

    return total_loss / len(loader.dataset)


def main(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load the pretrained ResNet50 encoder and colorization model.
    model, config = load_colorization_model(
        args.checkpoint_dir,
        device=device
    )

    # Load the CUB dataset.
    print("\nLoading CUB dataset...")

    source_dataset = load_dataset(
        "Multimodal-Fatima/CUB_train",
        split="train"
    )

    train_dataset = CUBColorizationDataset(
        source_dataset=source_dataset,
        split_csv=args.split_csv,
        split="train",
        image_size=224,
        augment=True
    )

    validation_dataset = CUBColorizationDataset(
        source_dataset=source_dataset,
        split_csv=args.split_csv,
        split="validation",
        image_size=224,
        augment=False
    )

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(validation_dataset)}")

    # Create DataLoaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # Only decoder parameters are trainable.
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    criterion = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.learning_rate
    )

    # Create output directory.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")
    history = []

    print("\nStarting colorization training...\n")

    for epoch in range(args.epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        validation_loss = validate(
            model,
            validation_loader,
            criterion,
            device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss
        })

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Validation Loss: {validation_loss:.4f}"
        )

        # Save the best model.
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "config": config
                },
                output_dir / "best_colorization_model.pth"
            )

            print("  Best model saved!")

        # Save training history after every epoch.
        with open(
            output_dir / "training_history.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "validation_loss"
                ]
            )
            writer.writeheader()
            writer.writerows(history)

    print("\nTraining completed!")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the CUB image colorization model"
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="outputs/transfer_resnet50_finetune"
    )

    parser.add_argument(
        "--split-csv",
        type=str,
        default="data/splits/cub_classification_split.csv"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/colorization"
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--loss", choices=["l1", "mse"], default="l1", help="Loss function used for training.")
    args = parser.parse_args()
    main(args)
    
    
