import hashlib
import json
import random
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".md", ".rs"}

EXCLUDED_DIRS = {
    ".git", ".github", "target", "node_modules", "book"
}

documents = []
seen = set()

for repo in sorted(RAW_DIR.iterdir()):
    if not repo.is_dir():
        continue

    for path in sorted(repo.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix not in EXTENSIONS:
            continue

        relative = path.relative_to(repo)

        if EXCLUDED_DIRS.intersection(relative.parts[:-1]):
            continue

        if path.stat().st_size > 500_000:
            continue

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        ).strip()

        if len(text) < 100:
            continue

        content_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if content_hash in seen:
            continue

        seen.add(content_hash)

        documents.append({
            "source": repo.name,
            "path": str(relative),
            "content": text,
        })

random.Random(42).shuffle(documents)

split = int(len(documents) * 0.9)

train_docs = documents[:split]
val_docs = documents[split:]

for name, docs in [
    ("train", train_docs),
    ("val", val_docs)
]:
    with open(OUTPUT_DIR / f"{name}.jsonl", "w") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("Total documents:", len(documents))
print("Training documents:", len(train_docs))
print("Validation documents:", len(val_docs))
print("Total characters:", sum(
    len(doc["content"]) for doc in documents
))