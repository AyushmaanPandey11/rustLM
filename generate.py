import argparse

import torch

from tokenizers import Tokenizer

from model.config import ModelConfig
from model.llm import RustLM


parser = argparse.ArgumentParser()

parser.add_argument(
    "--checkpoint",
    required=True
)

parser.add_argument(
    "--prompt",
    required=True
)

parser.add_argument(
    "--max-tokens",
    type=int,
    default=200
)

parser.add_argument(
    "--temperature",
    type=float,
    default=0.8
)

parser.add_argument(
    "--top-k",
    type=int,
    default=40
)

args = parser.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    args.checkpoint,
    map_location="cpu",
    weights_only=True
)

config = ModelConfig(
    **checkpoint["model_config"]
)

model = RustLM(config).to(device)

model.load_state_dict(
    checkpoint["model"]
)

model.eval()

tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

ids = [
    tokenizer.token_to_id("<bos>")
] + tokenizer.encode(args.prompt).ids

input_ids = torch.tensor(
    [ids],
    dtype=torch.long,
    device=device
)

output = model.generate(
    input_ids,
    max_new_tokens=args.max_tokens,
    temperature=args.temperature,
    top_k=args.top_k,
    eos_id=tokenizer.token_to_id("<eos>")
)

text = tokenizer.decode(
    output[0].tolist()
)

print(text)