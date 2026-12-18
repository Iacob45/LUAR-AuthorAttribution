"""Fetch the four files used for LUAR inference."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

WEIGHTS = Path("pretrained_weights/LUAR-CRUD")
REVISION = "27c903cfaaa8d8f8dc40df42b21e3aa96bfdc4ab"
FILES = {
    "config.json": "df2e852aabe2b4361ed9cca5b8112c3a7c336346d1928168b79839c0380d5927",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": "bd895662b8a553eed0270423b8cd7f0ba4d16c92f223a33b081973e1bfd805e4",
}


def ensure_file(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path
    if not path.exists():
        print("Downloading", path, flush=True)
        source = path.with_suffix(".part")
        with urlopen(url, timeout=120) as response, source.open("wb") as stream:
            copyfileobj(response, stream)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {source}. Check this file before retrying.")
    if source != path:
        source.replace(path)
    print("Verified", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for name, checksum in FILES.items():
        ensure_file(WEIGHTS / name, f"https://huggingface.co/rrivera1849/LUAR-CRUD/resolve/"
                    f"{REVISION}/{name}", checksum)
