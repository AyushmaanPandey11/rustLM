import argparse
import json
import math
import time

from pathlib import Path
from dataclasses import asdict
from contextlib import nullcontext

import torch

from tokenizers import Tokenizer

from model.config import ModelConfig
from model.llm import RustLM
from dataset import TokenDataset


parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    default="configs/cpu.json"
)

parser.add_argument(
    "--resume",
    default=None
)

args = parser.parse_args()

settings = json.loads(
    Path(args.config).read_text()
)

train_config = settings["training"]

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type == "cpu":

    torch.set_num_threads(
        train_config["cpu_threads"]
    )

tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

checkpoint = None

if args.resume:

    checkpoint = torch.load(
        args.resume,
        map_location="cpu",
        weights_only=True
    )

    model_config = ModelConfig(
        **checkpoint["model_config"]
    )

    if model_config.vocab_size != tokenizer.get_vocab_size():
        raise ValueError("Tokenizer vocabulary mismatch")

else:

    model_config = ModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        **settings["model"]
    )

model = RustLM(model_config).to(device)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

print("Device:", device)
print(f"Parameters: {parameter_count:,}")

train_data = TokenDataset(
    "data/processed/train.bin",
    model_config.context_length,
    train_config["batch_size"]
)

val_data = TokenDataset(
    "data/processed/val.bin",
    model_config.context_length,
    train_config["batch_size"]
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=train_config["learning_rate"],
    betas=(0.9, 0.95),
    weight_decay=0.1
)

use_cuda = device.type == "cuda"

use_bf16 = (
    use_cuda and
    torch.cuda.is_bf16_supported()
)

amp_dtype = (
    torch.bfloat16
    if use_bf16
    else torch.float16
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_cuda and not use_bf16
)


def autocast_context():

    if use_cuda:

        return torch.autocast(
            device_type="cuda",
            dtype=amp_dtype
        )

    return nullcontext()


def get_lr(step):

    max_lr = train_config["learning_rate"]

    min_lr = max_lr * 0.1

    warmup = train_config["warmup_steps"]

    total = train_config["max_steps"]

    if step < warmup:

        return max_lr * (step + 1) / warmup

    ratio = (step - warmup) / max(
        1, total - warmup
    )

    ratio = min(1.0, ratio)

    return min_lr + (
        0.5 * (max_lr - min_lr) *
        (1 + math.cos(math.pi * ratio))
    )


@torch.no_grad()
def evaluate():

    model.eval()

    results = {}

    for split, dataset in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = []

        for _ in range(
            train_config["eval_steps"]
        ):

            x, y = dataset.get_batch(device)

            with autocast_context():

                _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results


def save_checkpoint(step):

    Path("checkpoints").mkdir(
        exist_ok=True
    )

    checkpoint_path = Path(
        f"checkpoints/step_{step}.pt"
    )

    torch.save({

        "step": step,

        "model_config": asdict(
            model_config
        ),

        "model": model.state_dict(),

        "optimizer": optimizer.state_dict(),

        "scaler": scaler.state_dict(),

    }, checkpoint_path)

    print("Saved:", checkpoint_path)


start_step = 0

if checkpoint is not None:

    model.load_state_dict(
        checkpoint["model"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    if scaler.is_enabled() and checkpoint.get("scaler"):

        scaler.load_state_dict(
            checkpoint["scaler"]
        )

    start_step = checkpoint["step"]

    print("Resuming from:", start_step)


accumulation = train_config[
    "gradient_accumulation"
]

model.train()

start_time = time.time()

for step in range(
    start_step,
    train_config["max_steps"]
):

    lr = get_lr(step)

    for group in optimizer.param_groups:

        group["lr"] = lr

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss = 0.0

    # Gradient accumulation

    for _ in range(accumulation):

        x, y = train_data.get_batch(device)

        with autocast_context():

            _, loss = model(x, y)

            loss = loss / accumulation

        scaler.scale(loss).backward()

        total_loss += loss.detach().item()

    # Gradient clipping

    scaler.unscale_(optimizer)

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Parameter update

    scaler.step(optimizer)

    scaler.update()

    completed = step + 1

    if completed % 10 == 0:

        print(
            f"step={completed} "
            f"loss={total_loss:.4f} "
            f"lr={lr:.6f}"
        )

    if completed % train_config["eval_interval"] == 0:

        results = evaluate()

        perplexity = math.exp(
            min(results["val"], 80)
        )

        print(
            f"train_loss={results['train']:.4f} "
            f"val_loss={results['val']:.4f} "
            f"perplexity={perplexity:.2f}"
        )

        print(
            "Elapsed seconds:",
            round(time.time() - start_time)
        )

    if completed % train_config["checkpoint_interval"] == 0:

        save_checkpoint(completed)

save_checkpoint(train_config["max_steps"])