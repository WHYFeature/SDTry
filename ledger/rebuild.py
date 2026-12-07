import hashlib
import json
import sqlite3
import sys
from pathlib import Path


def rebuild(root, db):
    digests = json.loads((root/"digests.json").read_text())
    required = {"requests.json", "spec.json", "training.json", "replay.json", "result.ndjson"}
    if set(digests) != required:
        raise ValueError("Incomplete evidence manifest")
    with sqlite3.connect(db) as con:
        con.execute("begin")
        con.execute("drop table if exists evidence")
        con.execute("create table evidence(name text primary key, body text)")
        for name, expected in digests.items():
            data = (root/name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Corrupt evidence: {name}")
            con.execute("insert into evidence values (?,?)",(name,data.decode()))
        con.execute("insert into evidence values (?,?)",("digests.json",json.dumps(digests,sort_keys=True)))


if __name__ == "__main__":
    rebuild(*map(Path, sys.argv[1:]))
