import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

OUTPUT_DIR = Path("data/tokenizer")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = Tokenizer(
    BPE(unk_token="<unk>")
)

tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=4096,
    min_frequency=2,
    initial_alphabet=ByteLevel.alphabet(),
    special_tokens=[
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
    ],
)

def training_iterator():
    with open("data/processed/train.jsonl") as f:
        for line in f:
            yield json.loads(line)["content"]

tokenizer.train_from_iterator(
    training_iterator(),
    trainer=trainer,
)

tokenizer.save(
    str(OUTPUT_DIR / "tokenizer.json")
)

print("Vocabulary size:", tokenizer.get_vocab_size())

example = 'fn main() { println!("Hello, Rust!"); }'

encoded = tokenizer.encode(example)

print("Tokens:", encoded.tokens)
print("Token IDs:", encoded.ids)
print("Decoded:", tokenizer.decode(encoded.ids))