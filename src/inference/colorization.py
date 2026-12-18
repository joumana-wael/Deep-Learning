"""Single-image colorization inference for the CLI.

The colorization checkpoint written by src/train_colorization.py stores the full
model state (frozen ResNet encoder + U-Net decoder) and the encoder's transfer
config, so inference rebuilds the architecture without downloading weights and
without needing the original classification run directory.
"""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.data.transforms import ResizeAndPad
from src.models.colorization import ColorizationModel
from src.models.transfer_cnn import TransferCNN


def _resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available.")
    return torch.device(device)


def load_colorizer(checkpoint_path, device="cpu", encoder_config_path=None):
    path = Path(checkpoint_path)
    if path.is_dir():
        path = path / "best_colorization_model.pth"
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Not a colorization checkpoint (no model_state_dict): {path}")

    config = checkpoint.get("config")
    if encoder_config_path is not None:
        with Path(encoder_config_path).open(encoding="utf-8") as file:
            config = json.load(file)
    if not config:
        raise ValueError("Checkpoint has no encoder config; pass --encoder-config model_config.json.")

    encoder = TransferCNN(
        num_classes=config["num_classes"],
        backbone=config["backbone"],
        pretrained=False,
        strategy=config.get("strategy", "frozen"),
        dropout=config.get("dropout", 0.4),
    )
    model = ColorizationModel(encoder.features)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint.get("epoch")


def colorize(image_path, checkpoint_path, output_path, device="auto", image_size=224, encoder_config_path=None):
    """Colorize one image and save it. Returns a JSON-serialisable summary."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise ValueError(f"Image not found: {image_path}")
    output_path = Path(output_path)
    if output_path.exists():
        raise ValueError(f"Output already exists: {output_path}; choose a new path")

    device = _resolve_device(device)
    model, epoch = load_colorizer(checkpoint_path, device, encoder_config_path)

    try:
        image = Image.open(image_path).convert("RGB")
    except OSError as error:
        raise ValueError(f"Cannot read image {image_path}: {error}") from error

    rgb = TF.to_tensor(ResizeAndPad(size=image_size)(image))
    grayscale = TF.rgb_to_grayscale(rgb) * 2.0 - 1.0

    with torch.no_grad():
        prediction = model(grayscale.unsqueeze(0).to(device))[0].cpu()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image(((prediction + 1) / 2).clamp(0, 1)).save(output_path)

    return {
        "task": "colorization",
        "image": str(image_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": epoch,
        "output": str(output_path),
        "size": [image_size, image_size],
    }
