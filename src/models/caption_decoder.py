"""LSTM decoder for image caption generation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CaptionDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        feature_dim=2048,
        embed_dim=256,
        hidden_dim=512,
        pad_idx=0,
        dropout=0.1
    ):

        super().__init__()

        self.vocab_size = vocab_size
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        # Convert image features into initial LSTM states.
        self.image_to_hidden = nn.Linear(
            feature_dim,
            hidden_dim
        )

        self.image_to_cell = nn.Linear(
            feature_dim,
            hidden_dim
        )

        # Convert word IDs into dense embeddings.
        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx
        )

        self.dropout = nn.Dropout(dropout)

        # LSTM language decoder.
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # Predict the next word.
        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def initialize_hidden_state(self, image_features):

        if image_features.ndim != 2:
            raise ValueError(
                "Image features must have shape [batch, feature_dim]."
            )

        if image_features.size(1) != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} image features, "
                f"received {image_features.size(1)}."
            )

        hidden = torch.tanh(
            self.image_to_hidden(image_features)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.image_to_cell(image_features)
        ).unsqueeze(0)

        return hidden, cell

    def forward(self, image_features, captions):

        """
        Teacher-forced training forward pass.

        Args:
            image_features: [B, 2048]
            captions: [B, T], including SOS and EOS.

        Returns:
            logits: [B, T-1, vocab_size]
        """

        if captions.ndim != 2:
            raise ValueError(
                "Captions must have shape [batch, sequence_length]."
            )

        if image_features.size(0) != captions.size(0):
            raise ValueError(
                "Image and caption batch sizes must match."
            )

        if captions.size(1) < 2:
            raise ValueError(
                "Captions must contain at least SOS and EOS."
            )

        # Remove the final token.
        # The decoder predicts the next token at every position.
        inputs = captions[:, :-1]

        # Word IDs -> embeddings.
        embeddings = self.embedding(inputs)

        embeddings = self.dropout(embeddings)

        # Initialize hidden and cell states using image features.
        hidden, cell = self.initialize_hidden_state(
            image_features
        )

        # LSTM processes the caption sequence.
        outputs, _ = self.lstm(
            embeddings,
            (hidden, cell)
        )

        outputs = self.dropout(outputs)

        # Convert LSTM outputs into vocabulary predictions.
        logits = self.output_layer(outputs)

        return logits

    @torch.no_grad()
    def generate(
        self,
        image_features,
        sos_idx,
        eos_idx,
        max_length=30
    ):

        """
        Generate captions using greedy decoding.

        max_length includes the initial SOS token.
        Returned token IDs exclude SOS.
        """

        if max_length < 2:
            raise ValueError(
                "max_length must be at least 2."
            )

        self.eval()

        batch_size = image_features.size(0)

        hidden, cell = self.initialize_hidden_state(
            image_features
        )

        current_token = torch.full(
            (batch_size, 1),
            sos_idx,
            dtype=torch.long,
            device=image_features.device
        )

        generated_tokens = []

        # Reserve one position for SOS.
        for _ in range(max_length - 1):

            embeddings = self.embedding(current_token)

            outputs, (hidden, cell) = self.lstm(
                embeddings,
                (hidden, cell)
            )

            logits = self.output_layer(
                outputs[:, -1, :]
            )

            # Select the word with the highest probability.
            next_token = logits.argmax(dim=1)

            generated_tokens.append(next_token)

            current_token = next_token.unsqueeze(1)

            # Stop when every image has generated EOS.
            if (next_token == eos_idx).all():
                break

        if not generated_tokens:
            return torch.empty(
                (batch_size, 0),
                dtype=torch.long,
                device=image_features.device
            )

        return torch.stack(
            generated_tokens,
            dim=1
        )
