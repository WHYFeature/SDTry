"""Fetch only the pinned model files and verify their upstream object digests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

SPEC = json.loads(Path("binding/model.json").read_text())
MODEL = Path(".cache/models") / SPEC["revision"]


def matches(path, expected):
    if not path.exists():
        return False
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def prepare():
    MODEL.mkdir(parents=True, exist_ok=True)
    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name, expected in SPEC["files"].items():
        path = MODEL / name
        if matches(path, expected):
            continue
        tmp = path.with_suffix(".part")
        # Some byte-identical mirrors use different Git revisions.
        revision = os.getenv("SDTRY_MIRROR_REVISION", SPEC["revision"])
        url = f"{endpoint}/{SPEC['repo']}/resolve/{revision}/{name}"
        subprocess.run(["curl", "-fLsS", "--connect-timeout", "15", "--max-time", "600",
                        "--retry", "3", "-o", str(tmp), url], check=True)
        if not matches(tmp, expected):
            raise ValueError(f"Unexpected digest for {name}")
        tmp.replace(path)


if __name__ == "__main__":
    prepare()
