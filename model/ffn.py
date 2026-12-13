import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.dropout = config.dropout

        self.w_gate = nn.Linear(
            config.d_model,
            config.ffn_dim,
            bias=False
        )

        self.w_up = nn.Linear(
            config.d_model,
            config.ffn_dim,
            bias=False
        )

        self.w_down = nn.Linear(
            config.ffn_dim,
            config.d_model,
            bias=False
        )

    def forward(self, x):

        gate = F.silu(
            self.w_gate(x)
        )

        up = self.w_up(x)

        hidden = gate * up

        output = self.w_down(hidden)

        return F.dropout(
            output,
            p=self.dropout,
            training=self.training
        )