import json
import subprocess
from pathlib import Path

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "book": "https://github.com/rust-lang/book.git",
    "rust-by-example": "https://github.com/rust-lang/rust-by-example.git",
    "reference": "https://github.com/rust-lang/reference.git",
    "rustlings": "https://github.com/rust-lang/rustlings.git",
    "nomicon": "https://github.com/rust-lang/nomicon.git",
}

manifest = []

for name, url in SOURCES.items():
    target = RAW_DIR / name

    if not target.exists():
        print(f"Cloning {name}")

        subprocess.run(
            ["git", "clone", "--depth", "1", url, str(target)],
            check=True,
        )

    commit = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    manifest.append({
        "source": name,
        "url": url,
        "commit": commit,
    })

Path("data/manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

# run command: python scripts/collect_data.py


