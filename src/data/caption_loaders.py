"""Caption batching and DataLoader construction."""

import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from functools import partial
from src.models.transfer_cnn import IMAGENET_MEAN, IMAGENET_STD
from src.data.caption_dataset import CUBCaptionDataset
from src.data.transforms import build_classification_transform


def build_caption_transform():
    """Keep encoder inputs identical for training, evaluation and prediction."""
    return build_classification_transform(
        training=False, mean=IMAGENET_MEAN, std=IMAGENET_STD
    )


def caption_collate_fn(batch, pad_idx):

    images = torch.stack([
        item["image"] for item in batch
    ])

    captions = pad_sequence(
        [item["caption"] for item in batch],
        batch_first=True,
        padding_value=pad_idx
    )

    lengths = torch.tensor(
        [len(item["caption"]) for item in batch],
        dtype=torch.long
    )

    return {
        "images": images,
        "captions": captions,
        "lengths": lengths,
        "raw_captions": [
            item["raw_caption"] for item in batch
        ],
        "references": [
            item["references"] for item in batch
        ],
        "file_names": [
            item["file_name"] for item in batch
        ]
    }


def build_caption_dataloaders(
    source_dataset,
    vocabulary,
    split_csv,
    captions_path,
    batch_size=32,
    max_length=30,
    num_workers=0,
    seed=42
):

    transform = build_caption_transform()

    train_dataset = CUBCaptionDataset(
        source_dataset=source_dataset,
        split_csv=split_csv,
        captions_path=captions_path,
        split="train",
        vocabulary=vocabulary,
        transform=transform,
        max_length=max_length,
        all_captions=True
    )

    # Used for validation loss.
    val_loss_dataset = CUBCaptionDataset(
        source_dataset=source_dataset,
        split_csv=split_csv,
        captions_path=captions_path,
        split="validation",
        vocabulary=vocabulary,
        transform=transform,
        max_length=max_length,
        all_captions=True
    )

    # One image per record for caption generation.
    val_generation_dataset = CUBCaptionDataset(
        source_dataset=source_dataset,
        split_csv=split_csv,
        captions_path=captions_path,
        split="validation",
        vocabulary=vocabulary,
        transform=transform,
        max_length=max_length,
        all_captions=False
    )

    collator = partial(
        caption_collate_fn,
        pad_idx=vocabulary.pad_idx
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collator,
        generator=generator
    )

    val_loss_loader = DataLoader(
        val_loss_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator
    )

    val_generation_loader = DataLoader(
        val_generation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator
    )

    return {
        "train": train_loader,
        "validation_loss": val_loss_loader,
        "validation_generation": val_generation_loader
    }
