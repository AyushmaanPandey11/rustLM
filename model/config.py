from dataclasses import dataclass


@dataclass
class ModelConfig:

    vocab_size: int = 4096

    d_model: int = 128

    n_layers: int = 4

    n_heads: int = 4

    n_kv_heads: int = 2

    ffn_dim: int = 352

    context_length: int = 128

    dropout: float = 0.1

    rope_theta: float = 10000.0

    rms_eps: float = 1e-5

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def __post_init__(self):

        assert self.d_model % self.n_heads == 0

        assert self.n_heads % self.n_kv_heads == 0

        assert self.head_dim % 2 == 0