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
        """Generate captions using batched greedy decoding."""

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        self.eval()

        batch_size = image_features.size(0)
        device = image_features.device

        hidden, cell = self.initialize_hidden_state(
            image_features
        )

        current_token = torch.full(
            (batch_size, 1),
            sos_idx,
            dtype=torch.long,
            device=device
        )

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device
        )

        generated_tokens = []

        for _ in range(max_length - 1):

            embeddings = self.embedding(current_token)

            outputs, (hidden, cell) = self.lstm(
                embeddings,
                (hidden, cell)
            )

            logits = self.output_layer(outputs[:, -1, :])

            # Prevent special tokens from appearing in captions.
            logits[:, self.pad_idx] = float("-inf")
            logits[:, sos_idx] = float("-inf")

            next_token = logits.argmax(dim=1)

            # Finished captions remain padded.
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_idx),
                next_token
            )

            generated_tokens.append(next_token)

            finished = finished | (next_token == eos_idx)

            if finished.all():
                break

            current_token = next_token.unsqueeze(1)

        return torch.stack(generated_tokens, dim=1)


    @torch.no_grad()
    def generate_beam(
        self,
        image_features,
        sos_idx,
        eos_idx,
        max_length=30,
        beam_size=3,
        length_penalty=0.7
    ):
        """Generate captions using length-normalized beam search."""

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        if beam_size < 1:
            raise ValueError("beam_size must be positive.")

        if length_penalty < 0:
            raise ValueError("length_penalty must be nonnegative.")

        self.eval()

        device = image_features.device

        results = []

        def rank(candidate):

            tokens, score, _, _, _ = candidate

            length = max(len(tokens) - 1, 1)

            penalty = ((5.0 + length) / 6.0) ** length_penalty

            return score / penalty

        for feature in image_features:

            feature = feature.unsqueeze(0)

            hidden, cell = self.initialize_hidden_state(feature)

            beams = [
                ([sos_idx], 0.0, hidden, cell, False)
            ]

            for _ in range(max_length - 1):

                candidates = []

                for tokens, score, h, c, finished in beams:

                    if finished:
                        candidates.append(
                            (tokens, score, h, c, True)
                        )
                        continue

                    current_token = torch.tensor(
                        [[tokens[-1]]],
                        dtype=torch.long,
                        device=device
                    )

                    embeddings = self.embedding(current_token)

                    outputs, (new_h, new_c) = self.lstm(
                        embeddings,
                        (h, c)
                    )

                    logits = self.output_layer(
                        outputs[:, -1, :]
                    )

                    logits[:, self.pad_idx] = float("-inf")
                    logits[:, sos_idx] = float("-inf")

                    log_probs = F.log_softmax(logits, dim=-1)

                    values, indices = log_probs.topk(
                        min(beam_size, self.vocab_size - 2),
                        dim=-1
                    )

                    for value, index in zip(
                        values[0].tolist(),
                        indices[0].tolist()
                    ):

                        candidates.append((
                            tokens + [index],
                            score + value,
                            new_h,
                            new_c,
                            index == eos_idx
                        ))

                beams = sorted(
                    candidates,
                    key=rank,
                    reverse=True
                )[:beam_size]

                if all(beam[4] for beam in beams):
                    break

            best = max(beams, key=rank)

            # Exclude SOS from the returned sequence.
            results.append(best[0][1:])

        max_generated = max(map(len, results), default=0)

        padded = torch.full(
            (len(results), max_generated),
            self.pad_idx,
            dtype=torch.long,
            device=device
        )

        for i, tokens in enumerate(results):

            padded[i, :len(tokens)] = torch.tensor(
                tokens,
                dtype=torch.long,
                device=device
            )

        return padded
