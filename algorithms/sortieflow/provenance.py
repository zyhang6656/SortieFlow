"""Check source files against the experiment manifest."""

from hashlib import sha256
from pathlib import Path


def verify_sources(root: Path, files: dict) -> bool:
    if not files:
        raise ValueError("Empty source manifest")
    for name, expected in files.items():
        path = root / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source mismatch: {path}")
    return True
