"""Image-caption dataset for the CUB captioning task."""

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.vocabulary import tokenize


class CUBCaptionDataset(Dataset):

    def __init__(
        self,
        source_dataset,
        split_csv,
        captions_path,
        split,
        vocabulary,
        transform,
        max_length=30,
        all_captions=True
    ):

        if split not in {"train", "validation"}:
            raise ValueError(
                "Split must be train or validation."
            )

        if max_length < 2:
            raise ValueError(
                "Maximum length must be at least 2."
            )

        self.source_dataset = source_dataset
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_length = max_length

        # Match source images using their filenames.
        filenames = list(source_dataset["file_name"])

        if len(filenames) != len(set(filenames)):
            raise ValueError("Duplicate source filenames.")

        filename_to_index = {
            filename: index
            for index, filename in enumerate(filenames)
        }

        # Load selected image split.
        selected_files = set()

        with Path(split_csv).open(
            encoding="utf-8",
            newline=""
        ) as file:

            for row in csv.DictReader(file):

                if row["split"] == split:
                    selected_files.add(row["file_name"])

        # Load processed reference captions.
        self.records = []
        matched_files = set()

        with Path(captions_path).open(
            encoding="utf-8"
        ) as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                filename = record["file_name"]

                if filename not in selected_files:
                    continue

                if filename in matched_files:
                    raise ValueError(
                        f"Duplicate caption record: {filename}"
                    )

                if filename not in filename_to_index:
                    raise ValueError(
                        f"Missing source image: {filename}"
                    )

                references = [
                    caption
                    for caption in record["captions"]
                    if isinstance(caption, str)
                    and tokenize(caption)
                ]

                if not references:
                    raise ValueError(
                        f"No captions for {filename}"
                    )

                matched_files.add(filename)

                source_index = filename_to_index[filename]

                selected_captions = (
                    references
                    if all_captions
                    else references[:1]
                )

                for caption in selected_captions:

                    self.records.append({
                        "source_index": source_index,
                        "file_name": filename,
                        "caption": caption,
                        "references": references,
                    })

        missing = selected_files - matched_files

        if missing:
            raise ValueError(
                f"Missing captions for {len(missing)} images."
            )

        if not self.records:
            raise ValueError("Caption dataset is empty.")

        self.image_count = len(matched_files)

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        source_record = self.source_dataset[
            record["source_index"]
        ]

        image = source_record["image"].convert("RGB")

        image = self.transform(image)

        encoded_caption = self.vocabulary.encode(
            record["caption"],
            max_length=self.max_length
        )

        encoded_caption = torch.tensor(
            encoded_caption,
            dtype=torch.long
        )

        return {
            "image": image,
            "caption": encoded_caption,
            "raw_caption": record["caption"],
            "references": record["references"],
            "file_name": record["file_name"],
        }
