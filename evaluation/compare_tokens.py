"""Audit paired greedy runs and report each first mismatching output token."""
import argparse
from itertools import cycle, islice
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from assert_logs import check
from client import workload
from canonical import canonical_json, read_json, sha256, write_json
from journal import read_rows

from build_matrix import measured_count, validated_cells

PAIR_FIELDS = (
    "host_label", "profile", "target_revision", "simulated", "scope", "cell", "repeat",
    "cache", "request_payload", "requests_sha256", "order", "warmup_count", "warmup_order",
    "shuffle_seed", "concurrency", "retries", "timeout_s", "mock_cases",
)

def read_run(path):
    check(path)
    meta = read_json(path / "run.json")
    if meta["scope"] not in {"smoke", "performance"}:
        raise ValueError(f"{path}: requires a frozen smoke or performance workload")
    if meta["scope"] == "performance" and meta["cell"] not in validated_cells():
        raise ValueError(f"{path}: run cell differs from frozen load matrix")
    inputs = workload({"requests_ref": {meta["scope"]: f"requests/{meta['scope']}.jsonl"}},
                      meta["scope"], meta["cell"], None)
    if sha256(canonical_json(inputs)) != meta["requests_sha256"]:
        raise ValueError(f"{path}: frozen request SHA-256 mismatch")
    expected = [row["id"] for row in inputs]
    if meta["shuffle_seed"] is not None:
        random.Random(meta["shuffle_seed"]).shuffle(expected)
    concurrency = meta["cell"]["concurrency"] if meta["cell"] else 1
    if concurrency != meta["concurrency"]:
        raise ValueError(f"{path}: concurrency differs from frozen workload")
    count = measured_count(len(expected), concurrency) if meta["cell"] else len(expected)
    if meta["order"] != list(islice(cycle(expected), count)):
        raise ValueError(f"{path}: measurement order differs from frozen workload")
    if meta["warmup_order"] != list(islice(cycle(expected), meta["warmup_count"])):
        raise ValueError(f"{path}: warmup order differs from frozen workload")
    indexed = {}
    for row in read_rows(path / "requests.jsonl"):
        if row["phase"] != "measure":
            continue
        slot = row["request_index"]
        if slot not in indexed or row["attempt"] > indexed[slot]["attempt"]:
            indexed[slot] = row
    return meta, indexed

def compare(ar_dir, draft_dir):
    left, a_rows = read_run(ar_dir)
    right, d_rows = read_run(draft_dir)
    if left["run_id"] == right["run_id"] or left["method"] != "ar" or not (
        right["method"] == "native_dspark" or right["method"].startswith("external:")
    ):
        raise ValueError("comparison requires distinct AR and speculative runs")
    for field in PAIR_FIELDS:
        if left[field] != right[field]:
            raise ValueError(f"pair differs on {field}")
    if left["profile"] != "greedy" or left["request_payload"]["temperature"] != 0:
        raise ValueError("pair requires the greedy profile with temperature=0")
    different = []
    full_equal = 0
    prefix_equal = 0
    for index, sample in enumerate(left["order"]):
        ar, draft = a_rows[index], d_rows[index]
        row = {"request_index": index, "sample_id": sample}
        a_ids, d_ids = ar["token_ids"], draft["token_ids"]
        if any(item["status"] != "ok" or len(item["token_ids"]) != item["output_tokens"] for item in (ar, draft)):
            different.append({**row, "reason": "incomplete_token_record", "ar_status": ar["status"],
                              "draft_status": draft["status"], "ar_logged_tokens": len(a_ids),
                              "draft_logged_tokens": len(d_ids)})
            continue
        if a_ids[:128] == d_ids[:128]:
            prefix_equal += 1
        if a_ids != d_ids:
            mismatch = next((pos for pos, (a, d) in enumerate(zip(a_ids, d_ids)) if a != d),
                            min(len(a_ids), len(d_ids)))
            different.append({**row, "reason": "token_difference", "position_zero_based": mismatch,
                              "ar_token": a_ids[mismatch] if mismatch < len(a_ids) else None,
                              "draft_token": d_ids[mismatch] if mismatch < len(d_ids) else None})
        elif ar["finish_reason"] != draft["finish_reason"]:
            different.append({**row, "reason": "finish_reason_difference", "ar_finish": ar["finish_reason"],
                              "draft_finish": draft["finish_reason"]})
        else:
            full_equal += 1
    count = len(left["order"])
    return {
        "simulated": left["simulated"], "ar_run_id": left["run_id"], "draft_run_id": right["run_id"],
        "paired": count, "full_equal": full_equal, "prefix_128_equal": prefix_equal,
        "prefix_128_rate": prefix_equal / count, "differences": different,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ar_dir", type=Path)
    parser.add_argument("draft_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.ar_dir, args.draft_dir)
        if args.out:
            write_json(args.out, report)
        print(canonical_json(report).decode("utf-8"))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 1 if report["differences"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
