
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset

from src.inference.colorization import load_colorizer
from src.models.colorization import load_colorization_model
from src.models.colorization_dataset import CUBColorizationDataset


def evaluate(model, loader, device):
    model.eval()

    total_absolute_error = 0.0
    total_squared_error = 0.0
    total_pixels = 0

    with torch.no_grad():
        for grayscale, original_rgb in loader:
            grayscale = grayscale.to(device)
            original_rgb = original_rgb.to(device)

            predictions = model(grayscale)

            # Convert both images from [-1, 1] to [0, 1]
            predictions = ((predictions + 1) / 2).clamp(0, 1)
            original_rgb = ((original_rgb + 1) / 2).clamp(0, 1)

            difference = predictions - original_rgb

            total_absolute_error += difference.abs().sum().item()
            total_squared_error += (difference ** 2).sum().item()
            total_pixels += difference.numel()

    mae = total_absolute_error / total_pixels
    mse = total_squared_error / total_pixels

    psnr = float("inf") if mse == 0 else 10 * torch.log10(
        torch.tensor(1.0 / mse)
    ).item()

    return mae, psnr


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="outputs/colorization/best_colorization_model.pth"
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="outputs/transfer_resnet50_finetune"
    )
    parser.add_argument(
        "--split-csv",
        default="data/splits/cub_classification_split.csv"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/colorization"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--grayscale-baseline", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if args.grayscale_baseline:
        # A single channel broadcasts across R, G and B in evaluate().
        model = torch.nn.Identity()
        epoch = "N/A"
    elif args.split == "test":
        # The full checkpoint includes the frozen encoder and its configuration.
        model, epoch = load_colorizer(args.checkpoint, device=device)
        print("Loaded best checkpoint from epoch:", epoch)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model, _ = load_colorization_model(args.checkpoint_dir, device=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        epoch = checkpoint["epoch"]
        print("Loaded best checkpoint from epoch:", epoch)
        del checkpoint

    print("Loading dataset:", args.split)
    source_split = "test" if args.split == "test" else "train"
    source_dataset = load_dataset(
        f"Multimodal-Fatima/CUB_{source_split}", split=source_split
    )

    dataset = CUBColorizationDataset(
        source_dataset=source_dataset,
        split_csv=args.split_csv,
        split=args.split,
        image_size=224,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    print(f"{args.split.title()} images:", len(dataset))

    print("\nEvaluating...")

    mae, psnr = evaluate(model, loader, device)

    print("\n========== COLORIZATION RESULTS ==========")
    print(f"MAE:  {mae:.6f}")
    print(f"PSNR: {psnr:.4f} dB")
    print("==========================================")

    output_dir = Path(args.output_dir)
    if args.split == "test":
        output_dir /= "test"
    if args.grayscale_baseline:
        output_dir /= "grayscale_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "evaluation_metrics.csv"

    with open(results_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["MAE", mae])
        writer.writerow(["PSNR", psnr])
        writer.writerow([f"{args.split.title()} Images", len(dataset)])
        writer.writerow(["Best Checkpoint Epoch", epoch])

    print("\nResults saved to:", results_file)


if __name__ == "__main__":
    main()
