"""Validate evidence and rebuild the SQLite ledger from a run directory."""
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

MEMBERS = {"requests.json", "spec.json", "training.json", "replay.json", "result.ndjson"}
MANIFEST = "digests.json"
LEGACY = "6dbc3ab4b993ba1a2647a63877a45bf106f42cbf"
BEFORE_FIXED_WIDTH = "91dcd94f1227ec19cbe9b01f4a9ceb3c7e2e8105"


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def checksums(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def verified(read):
    files = {name: read(name) for name in MEMBERS}
    if checksums(files) != json.loads(read(MANIFEST)):
        raise ValueError("Evidence digest or manifest mismatch")
    return files


def members(source):
    return verified(lambda name: (source/name).read_bytes())


def portable(files, run_id):
    spec = json.loads(files["spec.json"])
    if spec.get("evidence_format") == 2:
        return files
    source_digests = checksums(files)
    cfg = spec["campaign"].copy()
    historical = "slo_ms" not in cfg
    if historical:
        if spec["git"] not in (LEGACY, BEFORE_FIXED_WIDTH):
            raise ValueError("Unknown historical protocol")
        path = Path(__file__).resolve().parents[1] / "campaign/legacy-6dbc3ab.json"
        cfg.update(json.loads(path.read_bytes()))
    # Keep the frozen prompt index. Input bodies/IDs and environment-local paths stay private.
    corpus = json.loads(files["requests.json"])
    index = {split: [{k: r[k] for k in ("id","task","length","sha256")} for r in rows]
             for split, rows in corpus.items()}
    public = {key: spec[key] for key in ("git","model","torch","cuda","transformers","python","kernel","gpu")}
    public.update(evidence_format=2, run_id=run_id, source_digests=source_digests, campaign=cfg,
                  scope=cfg["scope"], historical_protocol_annotation=historical)
    return {**files, "spec.json": encode(public), "requests.json": encode(index)}


def rebuild(root, db):
    files = portable(members(root),root.name)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("begin")
        con.execute("drop table if exists evidence")
        con.execute("create table evidence(name text primary key, body text)")
        files = {**files, MANIFEST: encode(checksums(files))}
        con.executemany("insert into evidence values (?,?)", [(n, b.decode()) for n,b in files.items()])


if __name__ == "__main__":
    rebuild(*map(Path, sys.argv[1:]))
