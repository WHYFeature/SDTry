"""Replay frozen chat requests, retaining a durable journal of every attempt."""
import asyncio
import os
from datetime import datetime, timezone
from itertools import cycle, islice
from pathlib import Path
import random
import re
import sys
from time import time

import httpx

from journal import append_row, exclusive_run, read_rows, write_metadata
from schemas import key, validate_request, validate_run, validate_sent
from streaming import receive, terminal_record

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "config"))
from make_manifest import manifest_hash
from canonical import canonical_json, read_json, sha256
from hashing import verify_manifest


def manifest_path(reference):
    # Archived manifests retain their original paths so their hashes stay valid.
    directory, separator, relative = reference.partition("/")
    directory = {"03_requests": "requests", "06_metrics": "metrics"}.get(directory, directory)
    return ROOT / (directory + separator + relative)


def workload(manifest, scope, cell, rows):
    if scope not in {"smoke", "performance", "fixture"}:
        raise ValueError(f"unsupported scope: {scope}")
    if scope != "performance" and cell is not None:
        raise ValueError("cell applies only to performance scope")
    if rows is None:
        if scope == "fixture":
            raise ValueError("fixture replay requires explicit rows")
        lock = "generated.sha256" if os.environ.get("SDTRY_WORKLOAD") == "generated" else "manifest.sha256"
        verify_manifest(ROOT / "requests" / lock)
        path = manifest_path(manifest["requests_ref"][scope])
        if path.resolve() != ROOT / "requests" / f"{scope}.jsonl":
            raise ValueError(f"{path}: request set is outside the freeze")
        rows = read_rows(path)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("request rows must have distinct IDs and at least one entry")
    by_id = {row["id"]: row for row in rows}
    if scope == "performance":
        if cell is None:
            raise ValueError("performance replay requires a load cell")
        ids = cell["sample_ids"]
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
            raise ValueError(f"{cell['cell_id']}: cell sample IDs do not match frozen requests")
        for sample_id in ids:
            row = by_id[sample_id]
            if (row["task"] != cell["task"] or row["target_tokens"] != cell["input_tokens"]
                    or cell["max_tokens"] not in row["output_limits"]):
                raise ValueError(f"{sample_id}: cell load does not match frozen sample")
        rows = [by_id[sample_id] for sample_id in ids]
    return rows


def run_plan(manifest, url, scope, cell, repeat, host_label, rows, shuffle_seed, cases, timeout_s):
    if manifest["cfg_hash"] != manifest_hash(manifest):
        raise ValueError("manifest cfg_hash does not match its contents")
    simulated = manifest["simulated"]
    if (scope == "fixture" or cases) and not simulated:
        raise ValueError("fixtures require a simulated manifest")
    if timeout_s is not None and not simulated:
        raise ValueError("the real run timeout is frozen by the manifest")
    if not simulated:
        hardware = manifest["hardware"]
        expected_url = hardware["endpoint"].rstrip("/") + "/v1/chat/completions"
        if url != expected_url or host_label != hardware["node"]:
            raise ValueError("request URL and host label must match the real manifest endpoint and node")
        if cell is not None and cell["concurrency"] > hardware["concurrency_limit"]:
            raise ValueError(f"{cell['cell_id']}: requested concurrency exceeds the manifest hardware limit")
    order = [row["id"] for row in rows]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    transport = manifest["transport"]
    warmup_count = transport["warmup_count"]
    warmup = list(islice(cycle(order), warmup_count))
    concurrency = 1 if cell is None else cell["concurrency"]
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    measure_count = max(len(order), concurrency * 3) if cell is not None else len(order)
    ordered = order * ((measure_count + len(order) - 1) // len(order))
    timeout = transport["timeout_s"] if timeout_s is None else timeout_s
    if not 0 < timeout < float("inf"):
        raise ValueError("timeout must be positive and finite")
    payload = {**manifest["sampling"], **manifest["stop"], "stream": True,
               "stream_options": {"include_usage": True}, "return_token_ids": True,
               "chat_template_kwargs": manifest["chat_template_kwargs"],
               "model": manifest["model"]["repo_id"]}
    payload["ignore_eos"] = scope == "performance"
    if cell is not None:
        payload["max_tokens"] = cell["max_tokens"]
    plan = {"scope": scope, "method": manifest["mode"], "cfg_hash": manifest["cfg_hash"],
            "simulated": simulated, "host_label": host_label, "endpoint": url,
            "repeat": repeat, "cell": cell, "order": ordered, "warmup_count": warmup_count,
            "warmup_order": warmup, "requests_sha256": sha256(canonical_json(rows)),
            "cache": manifest["cache"], "profile": manifest["profile"], "shuffle_seed": shuffle_seed,
            "concurrency": concurrency, "retries": transport["retries"], "timeout_s": timeout,
            "mock_cases": cases, "request_payload": payload, "target_revision": manifest["model"]["revision"]}
    return plan


def index_rows(rows, validator, meta):
    indexed = {}
    for row in rows:
        validator(row, meta)
        slot = key(row)
        if slot in indexed:
            raise ValueError(f"duplicate attempt: {slot}")
        indexed[slot] = row
    return indexed


async def run(manifest, url, output, *, scope="smoke", cell=None, repeat=1, host_label="local",
              rows=None, shuffle_seed=None, cases=None, timeout_s=None, hook=None):
    """Run or resume a batch with the same plan, returning finalized run.json metadata."""
    if rows is not None and scope != "fixture":
        raise ValueError("custom rows must use fixture scope")
    rows = workload(manifest, scope, cell, rows)
    by_id = {row["id"]: row for row in rows}
    cases = {**{row["id"]: row["case"] for row in rows if "case" in row}, **(cases or {})}
    if not cases.keys() <= by_id.keys():
        raise ValueError("mock case refers to a sample outside the replay")
    plan = run_plan(manifest, url, scope, cell, repeat, host_label, rows, shuffle_seed, cases, timeout_s)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_run(output):
        return await run_locked(output, plan, by_id, hook)


async def run_locked(output, plan, by_id, hook=None):
    metadata_path = output / "run.json"
    started = output / "sent.jsonl"
    finished = output / "requests.jsonl"
    if metadata_path.exists():
        meta = read_json(metadata_path)
        if any(meta.get(name) != value for name, value in plan.items()):
            raise ValueError(f"{output}: cannot resume with a different replay plan")
    else:
        if started.exists() or finished.exists():
            raise ValueError(f"{output}: replay journals have no run metadata")
        when = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        method = re.sub(r"[^a-zA-Z0-9_-]", "-", plan["method"])
        run_id = f"{method}-{plan['target_revision'][:8]}-{plan['cfg_hash']}-{when}"
        meta = {**plan, "run_id": run_id, "started_at": time(), "ended_at": None,
                "measurement_started_at": None, "measurement_ended_at": None}
        validate_run(meta, complete=False)
        write_metadata(metadata_path, meta)
    completed = meta["ended_at"] is not None
    validate_run(meta, complete=completed)
    sent = index_rows(read_rows(started, recover=not completed), validate_sent, meta)
    terminals = index_rows(read_rows(finished, recover=not completed), validate_request, meta)
    assert_matching_attempts(sent, terminals, complete=completed)
    if completed:
        assert_plan_complete(meta, terminals)
        return meta
    with started.open("ab") as sent_stream, finished.open("ab") as terminal_stream:
        for slot in (record for record in sent if record not in terminals):
            record = terminal_record(sent[slot], max(meta["started_at"], sent[slot]["sent_at"], time()))
            append_row(terminal_stream, record)
            terminals[slot] = record
        limits = httpx.Limits(max_connections=meta["concurrency"])
        async with httpx.AsyncClient(timeout=None, limits=limits, trust_env=False) as session:
            async def batch(phase, order):
                slots = asyncio.Semaphore(meta["concurrency"])
                async def one(index, sample_id):
                    async with slots:
                        await replay_slot(session, meta, sent_stream, terminal_stream, terminals,
                                          by_id[sample_id], phase, index)
                async with asyncio.TaskGroup() as tasks:
                    for index, sample_id in enumerate(order):
                        tasks.create_task(one(index, sample_id))
            await batch("warmup", meta["warmup_order"])
            if hook:
                hook(meta, "before")
            await batch("measure", meta["order"])
            if hook:
                hook(meta, "after")
    assert_plan_complete(meta, terminals)
    measure = [row for row in terminals.values() if row["phase"] == "measure"]
    meta.update(measurement_started_at=min(row["sent_at"] for row in measure),
                measurement_ended_at=max(row["ended_at"] for row in measure))
    meta["ended_at"] = max(time(), meta["measurement_ended_at"])
    validate_run(meta)
    write_metadata(metadata_path, meta)
    return meta


def assert_matching_attempts(sent, terminals, *, complete):
    if terminals.keys() - sent.keys():
        raise ValueError("terminal record has no sent event")
    if complete and terminals.keys() != sent.keys():
        raise ValueError("sent attempt has no terminal record")
    for slot, row in terminals.items():
        original = sent[slot]
        if row["sent_at"] < original["sent_at"] or any(
            row[field] != original[field] for field in ("run_id", "sample_id", "simulated")
        ):
            raise ValueError(f"terminal record disagrees with sent event: {slot}")


def assert_plan_complete(meta, terminals):
    by_request = {}
    for (phase, index, attempt), row in terminals.items():
        by_request.setdefault((phase, index), {})[attempt] = row
    for phase, order in (("warmup", meta["warmup_order"]), ("measure", meta["order"])):
        for index in range(len(order)):
            attempts = by_request.get((phase, index), {})
            for attempt in range(1, meta["retries"] + 2):
                slot = phase, index, attempt
                if attempt not in attempts:
                    raise ValueError(f"planned request has no terminal record: {slot}")
                if attempts[attempt]["status"] == "ok" or attempt > meta["retries"]:
                    if len(attempts) != attempt:
                        raise ValueError(f"unexpected retry after terminal attempt: {slot}")
                    break


async def replay_slot(session, meta, sent_stream, terminal_stream, terminals, row, phase, index):
    for attempt in range(1, meta["retries"] + 2):
        slot = phase, index, attempt
        existing = terminals.get(slot)
        if existing:
            if existing["status"] == "ok":
                return
            continue
        headers = {"X-Request-Id": f"{meta['run_id']}-{phase}-{index}-{attempt}", "X-Sample-Id": row["id"]}
        case = meta["mock_cases"].get(row["id"]) if phase == "measure" else None
        if case:
            headers["X-Mock-Case"] = case
        payload = {**meta["request_payload"], "messages": row["messages"]}
        request = session.build_request("POST", meta["endpoint"], headers=headers, json=payload)
        sent = {"run_id": meta["run_id"], "sample_id": row["id"], "phase": phase, "request_index": index,
                "attempt": attempt, "sent_at": max(time(), meta["started_at"]), "simulated": meta["simulated"]}
        append_row(sent_stream, sent)
        record, cancelled = await receive(session, request, sent, meta["timeout_s"])
        validate_request(record, meta)
        append_row(terminal_stream, record)
        terminals[slot] = record
        if cancelled:
            raise asyncio.CancelledError
        if record["status"] == "ok":
            return
