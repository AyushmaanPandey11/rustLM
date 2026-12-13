import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_dim,
        context_length,
        theta=10000.0
    ):

        super().__init__()

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        positions = torch.arange(
            context_length
        ).float()

        frequencies = torch.outer(
            positions,
            inv_freq
        )

        self.register_buffer(
            "cos",
            frequencies.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin",
            frequencies.sin(),
            persistent=False
        )

    def forward(self, x):

        seq_len = x.size(-2)

        cos = self.cos[:seq_len].to(x.dtype)
        sin = self.sin[:seq_len].to(x.dtype)

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        even = x[..., 0::2]
        odd = x[..., 1::2]

        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos

        return torch.stack(
            (rotated_even, rotated_odd),
            dim=-1
        ).flatten(-2)