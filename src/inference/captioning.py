"""Image captioning inference using a frozen ResNet50 and LSTM."""

from pathlib import Path

import torch

from PIL import Image
from torchvision import transforms

from src.models.transfer_cnn import load_transfer_model
from src.models.caption_decoder import CaptionDecoder
from src.data.vocabulary import Vocabulary


def resolve_device(device="auto"):

    if str(device) == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    return torch.device(device)


def load_captioning_model(checkpoint_path, device="auto"):

    device = resolve_device(device)

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise ValueError(
            f"Caption checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    vocab_path = checkpoint_path.parent / "vocab.json"

    if not vocab_path.is_file():
        raise ValueError(
            f"Vocabulary not found: {vocab_path}"
        )

    vocabulary = Vocabulary.load(vocab_path)

    config = checkpoint.get("config", {})

    # Support the original training path and portable paths.
    saved_path = checkpoint.get("encoder_dir")

    candidates = []

    if saved_path:
        candidates.append(Path(saved_path))

    if config.get("encoder_dir"):
        candidates.append(Path(config["encoder_dir"]))

    project_root = Path(__file__).resolve().parents[2]

    candidates.extend([
        project_root / "outputs/transfer_resnet50_finetune",
        checkpoint_path.parent.parent / "transfer_resnet50_finetune"
    ])

    encoder_dir = next(
        (
            path for path in candidates
            if (path / "best_model.pth").is_file()
            and (path / "model_config.json").is_file()
        ),
        None
    )

    if encoder_dir is None:
        raise ValueError(
            "The matching ResNet50 encoder checkpoint was not found."
        )

    encoder, _ = load_transfer_model(
        encoder_dir,
        device=device
    )

    encoder.requires_grad_(False)
    encoder.eval()

    decoder = CaptionDecoder(
        **checkpoint["decoder_config"]
    ).to(device)

    decoder.load_state_dict(
        checkpoint["decoder_state_dict"],
        strict=True
    )

    decoder.eval()

    if len(vocabulary) != decoder.vocab_size:
        raise ValueError(
            "Vocabulary size does not match decoder."
        )

    return encoder, decoder, vocabulary, checkpoint


def build_image_transform():

    return transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])


@torch.inference_mode()
def decode_features(
    decoder,
    features,
    vocabulary,
    method="greedy",
    beam_size=3,
    max_length=30,
    length_penalty=0.7
):

    if method == "greedy":

        token_ids = decoder.generate(
            features,
            sos_idx=vocabulary.sos_idx,
            eos_idx=vocabulary.eos_idx,
            max_length=max_length
        )

    elif method == "beam":

        token_ids = decoder.generate_beam(
            features,
            sos_idx=vocabulary.sos_idx,
            eos_idx=vocabulary.eos_idx,
            max_length=max_length,
            beam_size=beam_size,
            length_penalty=length_penalty
        )

    else:
        raise ValueError(
            f"Unsupported generation method: {method}"
        )

    return [
        vocabulary.decode(tokens)
        for tokens in token_ids.cpu().tolist()
    ]


@torch.inference_mode()
def generate_caption(
    image_path,
    checkpoint_path,
    device="auto",
    method="greedy",
    beam_size=3,
    max_length=None
):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise ValueError(
            f"Image not found: {image_path}"
        )

    device = resolve_device(device)

    encoder, decoder, vocabulary, checkpoint = (
        load_captioning_model(checkpoint_path, device)
    )

    if max_length is None:
        max_length = checkpoint.get(
            "config", {}
        ).get("max_caption_length", 30)

    transform = build_image_transform()

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        tensor = transform(image).unsqueeze(0).to(device)

    features = encoder.extract_features(tensor)

    captions = decode_features(
        decoder,
        features,
        vocabulary,
        method=method,
        beam_size=beam_size,
        max_length=max_length
    )

    return {
        "task": "caption",
        "image": str(image_path),
        "caption": captions[0]
    }
