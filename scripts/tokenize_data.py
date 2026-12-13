import json

import numpy as np
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

bos = tokenizer.token_to_id("<bos>")
eos = tokenizer.token_to_id("<eos>")

assert tokenizer.get_vocab_size() <= 65536

for split in ["train", "val"]:

    count = 0

    input_path = f"data/processed/{split}.jsonl"
    output_path = f"data/processed/{split}.bin"

    with open(input_path) as source, \
         open(output_path, "wb") as target:

        for line in source:

            document = json.loads(line)

            ids = tokenizer.encode(
                document["content"]
            ).ids

            ids = [bos] + ids + [eos]

            array = np.asarray(
                ids,
                dtype="<u2"
            )

            array.tofile(target)

            count += len(ids)

    print(f"{split}: {count:,} tokens")