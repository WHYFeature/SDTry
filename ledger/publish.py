"""Publish a checksummed, independently reproducible run directory."""
import hashlib
import os
import tempfile
from pathlib import Path

from analysis.report import report
from ledger.rebuild import MANIFEST, checksums, encode, members, portable, rebuild


def publish(source, evidence_dir, report_dir):
    run_id = source.name
    target = evidence_dir/run_id
    out = report_dir/run_id
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    files = portable(members(source), run_id)
    with tempfile.TemporaryDirectory(dir=evidence_dir) as tmp:
        stage = Path(tmp)/run_id
        stage.mkdir()
        for name,data in files.items():
            (stage/name).write_bytes(data)
        (stage/MANIFEST).write_bytes(encode(checksums(files)))
        rebuild(source,Path(tmp)/"original.sqlite")
        rebuild(stage,Path(tmp)/"public.sqlite")
        result = report(Path(tmp)/"public.sqlite").encode()
        if result != report(Path(tmp)/"original.sqlite").encode():
            raise ValueError("Published evidence changes report")
        if target.exists():
            if checksums(members(target)) != checksums(files):
                raise ValueError("Refusing to overwrite different evidence")
        else:
            stage.rename(target)
        with tempfile.NamedTemporaryFile(dir=out,delete=False) as f:
            f.write(result)
        os.replace(f.name,out/"report.json")
    return hashlib.sha256(result).hexdigest()


if __name__ == "__main__":
    import sys
    print(publish(Path(sys.argv[1]),Path("evidence"),Path("reports")))
