"""Hash potentially large files without keeping them in memory."""
import hashlib
import re

def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def verify_manifest(path):
    entries = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        expected, delimiter, name = line.partition("  ")
        if not delimiter or not name or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(f"{path}:{number}: malformed SHA-256 entry")
        target = (path.parent / name).resolve()
        if not target.is_relative_to(path.parent.resolve()) or target in entries:
            raise ValueError(f"{path}: invalid or duplicate path {name}")
        entries.add(target)
        if not target.is_file() or file_sha256(target) != expected:
            raise ValueError(f"{target}: missing file or SHA-256 mismatch")
    required = {path.parent.resolve() / name for name in ("smoke.jsonl", "performance.jsonl", "lengths.md")}
    if not required <= entries:
        raise ValueError(f"{path}: missing entries {sorted(str(p.name) for p in required - entries)}")
