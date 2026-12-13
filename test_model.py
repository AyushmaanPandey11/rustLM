import torch

from model.config import ModelConfig
from model.llm import RustLM

config = ModelConfig()

model = RustLM(config)

x = torch.randint(
    0,
    config.vocab_size,
    (2, 32)
)

y = torch.randint(
    0,
    config.vocab_size,
    (2, 32)
)

logits, loss = model(x, y)

assert logits.shape == (
    2, 32, config.vocab_size
)

assert torch.isfinite(loss)

loss.backward()

print("Logits shape:", logits.shape)

print("Loss:", loss.item())

print("Parameters:", sum(
    p.numel() for p in model.parameters()
))

print("Forward and backward pass successful")

# Verify causal masking

model.eval()

with torch.no_grad():

    original, _ = model(x)

    modified = x.clone()

    modified[:, 16:] = torch.randint(
        0,
        config.vocab_size,
        (2, 16)
    )

    changed, _ = model(modified)

    assert torch.allclose(
        original[:, :16],
        changed[:, :16],
        atol=1e-5,
        rtol=1e-5
    )

print("Causal masking test successful")


# python test_model.py