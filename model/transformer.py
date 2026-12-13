import torch.nn as nn

from .normalization import RMSNorm
from .attention import GroupedQueryAttention
from .ffn import SwiGLU


class TransformerBlock(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.attn_norm = RMSNorm(
            config.d_model,
            config.rms_eps
        )

        self.ffn_norm = RMSNorm(
            config.d_model,
            config.rms_eps
        )

        self.attention = GroupedQueryAttention(
            config
        )

        self.ffn = SwiGLU(config)

    def forward(self, x, rope):

        x = x + self.attention(
            self.attn_norm(x),
            rope
        )

        x = x + self.ffn(
            self.ffn_norm(x)
        )

        return x