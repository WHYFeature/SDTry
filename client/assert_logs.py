"""Validate run metadata, ordered replay coverage and one terminal per sent attempt."""
import argparse
from pathlib import Path

from client import assert_matching_attempts, assert_plan_complete, index_rows
from canonical import read_json
from journal import read_rows
from schemas import validate_request, validate_run, validate_sent


def check(directory):
    directory = Path(directory)
    meta = read_json(directory / "run.json")
    validate_run(meta)
    sent = index_rows(read_rows(directory / "sent.jsonl"), validate_sent, meta)
    terminals = index_rows(read_rows(directory / "requests.jsonl"), validate_request, meta)
    assert_matching_attempts(sent, terminals, complete=True)
    assert_plan_complete(meta, terminals)
    for phase, expected in (("warmup", meta["warmup_order"]), ("measure", meta["order"])):
        actual = [row["sample_id"] for row in sent.values() if row["phase"] == phase and row["attempt"] == 1]
        if actual != expected:
            raise ValueError(f"{phase} sent order disagrees with the replay plan")
    measure = [row for row in terminals.values() if row["phase"] == "measure"]
    window = min(row["sent_at"] for row in measure), max(row["ended_at"] for row in measure)
    if window != (meta["measurement_started_at"], meta["measurement_ended_at"]):
        raise ValueError("measurement window disagrees with request clocks")
    return len(terminals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        count = check(args.directory)
    except (KeyError, OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{args.directory}: {error}\n")
    print(f"{args.directory}: {count} terminal attempts verified")


if __name__ == "__main__":
    main()
