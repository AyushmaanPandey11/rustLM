import torch
import torch.nn as nn
import torch.nn.functional as F

from .normalization import RMSNorm
from .transformer import TransformerBlock
from .rope import RotaryEmbedding


class RustLM(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        self.embedding = nn.Embedding(
            config.vocab_size,
            config.d_model
        )

        self.rope = RotaryEmbedding(
            config.head_dim,
            config.context_length,
            config.rope_theta
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layers)
        ])

        self.final_norm = RMSNorm(
            config.d_model,
            config.rms_eps
        )

        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False
        )

        self.apply(self._init_weights)

        # Weight tying

        self.lm_head.weight = self.embedding.weight

    def _init_weights(self, module):

        if isinstance(
            module,
            (nn.Linear, nn.Embedding)
        ):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, input_ids, targets=None):

        B, T = input_ids.shape

        assert T <= self.config.context_length

        # Token embeddings

        x = self.embedding(input_ids)

        # Transformer blocks

        for block in self.blocks:

            x = block(x, self.rope)

        # Final normalization

        x = self.final_norm(x)

        # Vocabulary logits

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(
                    -1, self.config.vocab_size
                ),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40,
        eos_id=None
    ):

        for _ in range(max_new_tokens):

            context = input_ids[
                :, -self.config.context_length:
            ]

            logits, _ = self(context)

            logits = logits[:, -1, :]

            logits = logits / max(
                temperature,
                1e-5
            )

            if top_k > 0:

                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                logits = logits.masked_fill(
                    logits < values[:, -1:],
                    float("-inf")
                )

            probabilities = F.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

            if eos_id is not None:

                if (next_token == eos_id).all():
                    break

        return input_ids