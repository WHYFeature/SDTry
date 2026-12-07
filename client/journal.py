"""Append and fsync each attempt; discard only an incomplete final write on resume."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from canonical import canonical_json


@contextmanager
def exclusive_run(directory):
    path = directory / ".run.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            from msvcrt import LK_NBLCK, locking
            stream.seek(0)
            try:
                locking(stream.fileno(), LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"{directory}: run directory already in use") from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError(f"{directory}: run directory already in use") from error
        yield


def read_rows(path, *, recover=False):
    if recover and not path.exists():
        return []
    rows = []
    with path.open("r+b" if recover else "rb") as stream:
        while line := stream.readline():
            offset = stream.tell() - len(line)
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError(f"{path}:{len(rows) + 1}: incomplete JSONL write")
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                rows.append(json.loads(line))
            except (UnicodeError, ValueError) as error:
                raise ValueError(f"{path}:{len(rows) + 1}: {error}") from error
    return rows


def append_row(stream, row):
    stream.write(canonical_json(row) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_metadata(path, row):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        append_row(stream, row)
    temporary.replace(path)
