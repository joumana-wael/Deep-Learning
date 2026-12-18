"""Tokenization and vocabulary for image captioning."""

import re
import json
from collections import Counter
from pathlib import Path


def tokenize(text):
    """Convert a caption into lowercase word tokens."""
    return re.findall(
        r"[a-z]+(?:'[a-z]+)?",
        text.lower()
    )


class Vocabulary:

    PAD = "<PAD>"
    SOS = "<SOS>"
    EOS = "<EOS>"
    UNK = "<UNK>"

    def __init__(self, min_freq=2):

        if min_freq < 1:
            raise ValueError("min_freq must be positive.")

        self.min_freq = min_freq

        self.word2idx = {
            self.PAD: 0,
            self.SOS: 1,
            self.EOS: 2,
            self.UNK: 3,
        }

        self.idx2word = {
            index: word
            for word, index in self.word2idx.items()
        }

    @property
    def pad_idx(self):
        return self.word2idx[self.PAD]

    @property
    def sos_idx(self):
        return self.word2idx[self.SOS]

    @property
    def eos_idx(self):
        return self.word2idx[self.EOS]

    @property
    def unk_idx(self):
        return self.word2idx[self.UNK]

    def __len__(self):
        return len(self.word2idx)

    def build(self, captions):
        """Build vocabulary from training captions."""

        counts = Counter()

        for caption in captions:
            counts.update(tokenize(caption))

        for word, frequency in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0])
        ):
            if frequency >= self.min_freq:
                if word not in self.word2idx:
                    index = len(self.word2idx)

                    self.word2idx[word] = index
                    self.idx2word[index] = word

        return self

    def encode(self, caption, max_length=None):
        """Convert a caption into integer token IDs."""

        tokens = tokenize(caption)

        if max_length is not None:
            if max_length < 2:
                raise ValueError(
                    "max_length must be at least 2."
                )

            tokens = tokens[:max_length - 2]

        encoded = [self.sos_idx]

        encoded.extend(
            self.word2idx.get(word, self.unk_idx)
            for word in tokens
        )

        encoded.append(self.eos_idx)

        return encoded

    def decode(self, indices):
        """Convert integer token IDs back into text."""

        words = []

        for index in indices:
            index = int(index)

            if index == self.eos_idx:
                break

            if index in (self.pad_idx, self.sos_idx):
                continue

            words.append(
                self.idx2word.get(index, self.UNK)
            )

        return " ".join(words)

    def save(self, path):
        """Save vocabulary to a JSON file."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "min_freq": self.min_freq,
                    "word2idx": self.word2idx,
                },
                file,
                indent=2
            )

    @classmethod
    def load(cls, path):
        """Load a saved vocabulary."""

        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        vocab = cls(min_freq=data["min_freq"])

        vocab.word2idx = data["word2idx"]

        vocab.idx2word = {
            index: word
            for word, index in vocab.word2idx.items()
        }

        return vocab
