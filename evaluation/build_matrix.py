from pathlib import Path
from canonical import read_json

def validated_cells():
    return read_json(Path(__file__).resolve().parents[1] / "requests/cells.json")

def measured_count(size, concurrency):
    return size * ((max(size, concurrency * 3) + size - 1) // size)
