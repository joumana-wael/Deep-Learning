
import csv
import random

import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from PIL import ImageOps

from src.data.transforms import ResizeAndPad


class CUBColorizationDataset(Dataset):
    def __init__(
        self,
        source_dataset,
        split_csv,
        split,
        image_size=224,
        augment=False
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be 'train', 'validation' or 'test'")

        self.source_dataset = source_dataset
        self.split = split
        self.augment = augment and split == "train"
        self.resize = ResizeAndPad(size=image_size)

        # Map each image filename to its position in the source dataset.
        filenames = source_dataset["file_name"]

        self.filename_to_index = {}

        for index, filename in enumerate(filenames):
            if filename in self.filename_to_index:
                raise ValueError(f"Duplicate filename in source dataset: {filename}")

            self.filename_to_index[filename] = index

        if split == "test":
            if len(filenames) != 5794:
                raise ValueError("Expected 5,794 official CUB test images")
            with open(split_csv, newline="", encoding="utf-8") as file:
                if any(row["file_name"] in self.filename_to_index for row in csv.DictReader(file)):
                    raise ValueError("Test filenames overlap with training or validation")
            self.indices = list(range(len(filenames)))
            return

        self.indices = []
        seen_filenames = set()

        # Read the existing classification split.
        with open(split_csv, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            required_columns = {"file_name", "label", "split"}

            if not required_columns.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Split CSV must contain these columns: {required_columns}"
                )

            for row in reader:
                filename = row["file_name"]
                row_split = row["split"]

                if filename in seen_filenames:
                    raise ValueError(f"Duplicate filename in split CSV: {filename}")

                seen_filenames.add(filename)

                if filename not in self.filename_to_index:
                    raise ValueError(
                        f"Image not found in source dataset: {filename}"
                    )

                if row_split not in ("train", "validation"):
                    raise ValueError(f"Invalid split value: {row_split}")

                if row_split == self.split:
                    source_index = self.filename_to_index[filename]
                    self.indices.append(source_index)

        if not self.indices:
            raise ValueError(f"No images found for split: {self.split}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]

        # Load the original color image.
        image = self.source_dataset[source_index]["image"].convert("RGB")

        # Resize while preserving the image's aspect ratio.
        image = self.resize(image)

        # Apply augmentation before creating the grayscale image.
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)

        # Convert the RGB image into a tensor in [0, 1].
        rgb = TF.to_tensor(image)

        # Generate a grayscale version from the same RGB image.
        grayscale = TF.rgb_to_grayscale(rgb)

        # Convert both tensors from [0, 1] to [-1, 1].
        rgb = rgb * 2.0 - 1.0
        grayscale = grayscale * 2.0 - 1.0

        return grayscale, rgb
