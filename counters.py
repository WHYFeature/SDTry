"""Single-TP, single-scheduler histogram of actual verification rounds."""
import mmap
import os
from pathlib import Path
import struct

from settings import K

WORD = struct.Struct("<Q")
SIZE = WORD.size * (K + 1) ** 2
_buffer = None


def record(verified, accepted):
    global _buffer
    if not 0 <= accepted <= verified <= K:
        raise ValueError(f"invalid verification observation {verified}, {accepted}")
    if not verified:
        return
    if _buffer is None:
        with open(os.environ["SDTRY_ROUNDS"], "r+b") as stream:
            _buffer = mmap.mmap(stream.fileno(), SIZE)
    offset = (verified * (K + 1) + accepted) * WORD.size
    WORD.pack_into(_buffer, offset, WORD.unpack_from(_buffer, offset)[0] + 1)


def snapshot(path):
    data = Path(path).read_bytes()
    if len(data) != SIZE:
        raise ValueError("incomplete verification histogram")
    return [count for count, in WORD.iter_unpack(data)]


def normalize(before, after):
    positions = [[0, 0, 0] for _ in range(K)]
    rounds = 0
    for slot, (a, b) in enumerate(zip(before, after, strict=True)):
        verified, accepted = divmod(slot, K + 1)
        count = b - a
        if count < 0 or (count and not 0 <= accepted <= verified <= K):
            raise ValueError("invalid verification counter delta")
        rounds += count
        for pos in range(verified):
            positions[pos][0] += count
            if pos <= accepted:
                positions[pos][1] += count
            if pos < accepted:
                positions[pos][2] += count
    return dict(num_rounds=rounds, num_verified=sum(p[0] for p in positions),
                num_accepted=sum(p[2] for p in positions), positions=positions)
