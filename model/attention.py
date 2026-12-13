import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.n_heads = config.n_heads

        self.n_kv_heads = config.n_kv_heads

        self.head_dim = config.head_dim

        self.dropout = config.dropout

        self.groups = (
            self.n_heads // self.n_kv_heads
        )

        self.q_proj = nn.Linear(
            config.d_model,
            self.n_heads * self.head_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            config.d_model,
            self.n_kv_heads * self.head_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            config.d_model,
            self.n_kv_heads * self.head_dim,
            bias=False
        )

        self.o_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False
        )

        mask = torch.triu(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            ),
            diagonal=1
        )

        self.register_buffer(
            "causal_mask",
            mask,
            persistent=False
        )

    def forward(self, x, rope):

        B, T, D = x.shape

        # Step 1: QKV projections

        q = self.q_proj(x).view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            B, T, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            B, T, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        # Step 2: Rotary position embeddings

        q = rope(q)
        k = rope(k)

        # Step 3: Share KV heads

        k = k.repeat_interleave(
            self.groups,
            dim=1
        )

        v = v.repeat_interleave(
            self.groups,
            dim=1
        )

        # Step 4: Attention scores

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Step 5: Causal masking

        scores = scores.masked_fill(
            self.causal_mask[:T, :T],
            float("-inf")
        )

        # Step 6: Softmax

        weights = F.softmax(
            scores.float(),
            dim=-1
        ).to(q.dtype)

        # Step 7: Attention dropout

        weights = F.dropout(
            weights,
            p=self.dropout,
            training=self.training
        )

        # Step 8: Weighted value aggregation

        output = weights @ v

        # Step 9: Merge attention heads

        output = output.transpose(
            1, 2
        ).contiguous().view(B, T, D)

        # Step 10: Output projection

        output = self.o_proj(output)

        return F.dropout(
            output,
            p=self.dropout,
            training=self.training
        )