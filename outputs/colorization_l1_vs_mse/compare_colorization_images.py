"""Create the fixed-image L1/MSE report figure from local checkpoints."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset, load_dataset

# Choose categories for visible differences in color and setting before inference.
SPECIES = (
    ("Black_Footed_Albatross", "Black-footed Albatross"),
    ("Red_Winged_Blackbird", "Red-winged Blackbird"),
    ("Painted_Bunting", "Painted Bunting"),
    ("Anna_Hummingbird", "Anna's Hummingbird"),
    ("Pileated_Woodpecker", "Pileated Woodpecker"),
)


def to_display(tensor):
    return ((tensor + 1) / 2).clamp(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--l1", type=Path, required=True)
    parser.add_argument("--mse", type=Path, required=True)
    parser.add_argument("--cached-arrow", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    source_split = "test" if args.split == "test" else "train"
    if args.split == "test":
        args.output_dir /= "test"

    sys.path.insert(0, str(args.repo.resolve()))
    from src.models.colorization import ColorizationModel
    from src.models.colorization_dataset import CUBColorizationDataset
    from src.models.transfer_cnn import TransferCNN

    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = (
        Dataset.from_file(str(args.cached_arrow))
        if args.cached_arrow
        else load_dataset(f"Multimodal-Fatima/CUB_{source_split}", split=source_split)
    )
    split_csv = args.repo / "data/splits/cub_classification_split.csv"
    dataset = CUBColorizationDataset(source, split_csv, args.split, augment=False)
    assert len(dataset) == (5794 if args.split == "test" else 1200)
    filenames = source["file_name"]
    image_ids = source["id"]
    indices = [
        next(i for i, source_index in enumerate(dataset.indices)
             if filenames[source_index].startswith(prefix + "_"))
        for prefix, _ in SPECIES
    ]
    pairs = [dataset[i] for i in indices]
    gray = torch.stack([pair[0] for pair in pairs])
    rgb = torch.stack([pair[1] for pair in pairs])

    predictions = []
    for label, path, expected_epoch, expected_mae in (
        ("L1", args.l1, 17, 0.034587),
        ("MSE", args.mse, 20, 0.036010),
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert checkpoint["epoch"] == expected_epoch
        assert abs(checkpoint["validation_mae"] - expected_mae) < 0.000001
        config = checkpoint["config"]
        encoder = TransferCNN(
            num_classes=config["num_classes"],
            backbone=config["backbone"],
            pretrained=False,
            strategy=config["strategy"],
            dropout=config["dropout"],
        )
        model = ColorizationModel(encoder.features)
        # The full colorization checkpoint already includes the frozen encoder.
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        with torch.inference_mode():
            output = model(gray)
        assert output.shape == rgb.shape and torch.isfinite(output).all().item()
        predictions.append(output)
        print(f"{label}: epoch {checkpoint['epoch']}, prediction shape {tuple(output.shape)}", flush=True)
        del checkpoint, model, encoder

    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = []
    fig, axes = plt.subplots(len(indices), 4, figsize=(9.4, 12.7), layout="constrained")
    for column, label in enumerate(("Grayscale input", "L1 prediction", "MSE prediction", "Original RGB")):
        axes[0, column].set_title(label, fontsize=12, pad=8)
    for row_index, (sample_index, (_, species)) in enumerate(zip(indices, SPECIES)):
        filename = filenames[dataset.indices[sample_index]]
        image_id = image_ids[dataset.indices[sample_index]]
        record.append((image_id, sample_index, species, filename))
        for j, tensor in enumerate((gray, *predictions, rgb)):
            ax = axes[row_index, j]
            image = to_display(tensor[row_index])
            if j == 0:
                ax.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
                ax.set_xlabel(f"{species}\nImage ID {image_id}", fontsize=9, labelpad=3)
            else:
                ax.imshow(image.permute(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.savefig(args.output_dir / "l1_vs_mse_image_grid.png", dpi=220, facecolor="white")
    with (args.output_dir / "l1_vs_mse_image_ids.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", f"{args.split}_index", "species", "filename"))
        writer.writerows(record)
    print(record)


if __name__ == "__main__":
    main()
