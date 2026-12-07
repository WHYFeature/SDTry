"""Frozen run and request log fields for streaming replay."""
from math import isfinite

STATUSES = {"ok", "timeout", "interrupted", "cancelled", "error"}
TOKEN_SOURCES = {"usage", "stream_token_ids", "stream_blocks"}


def require(condition, field):
    if not condition:
        raise ValueError(f"invalid {field}")


def timestamp(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def key(row):
    return row["phase"], row["request_index"], row["attempt"]


def validate_sent(row, run):
    require(row["run_id"] == run["run_id"], "run_id")
    require(row["simulated"] is run["simulated"], "simulated")
    require(row["phase"] in ("warmup", "measure"), "phase")
    require(type(row["request_index"]) is int and row["request_index"] >= 0, "request_index")
    require(type(row["attempt"]) is int and 1 <= row["attempt"] <= run["retries"] + 1, "attempt")
    order = run["warmup_order"] if row["phase"] == "warmup" else run["order"]
    require(row["request_index"] < len(order), "request_index outside plan")
    require(row["sample_id"] == order[row["request_index"]], "sample_id outside plan")
    require(timestamp(row["sent_at"]) and row["sent_at"] >= run["started_at"], "sent_at")


def validate_request(row, run):
    validate_sent(row, run)
    require(row["status"] in STATUSES, "status")
    require(timestamp(row["ended_at"]) and row["ended_at"] >= row["sent_at"], "ended_at")
    first, last = row["first_token_at"], row["last_token_at"]
    if first is None:
        require(last is None, "last_token_at without first_token_at")
    else:
        require(timestamp(first) and timestamp(last)
                and row["sent_at"] <= first <= last <= row["ended_at"], "token timestamps")
    ids = row["token_ids"]
    require(isinstance(ids, list) and all(type(token) is int and token >= 0 for token in ids), "token_ids")
    require(isinstance(row["output"], str) and isinstance(row["reasoning"], str), "output text")
    if row["status"] == "ok":
        count = row["output_tokens"]
        require(type(count) is int and count >= 0, "output_tokens")
        require((count > 0) == (first is not None), "output_tokens and timestamps")
        require(row["token_count_source"] in TOKEN_SOURCES, "token_count_source")
        require(isinstance(row["finish_reason"], str) and bool(row["finish_reason"]), "finish_reason")
        require(row["error_class"] is None, "error_class for successful request")
        tpot = (last - first) * 1000 / (count - 1) if count > 1 else None
        require(row["tpot_ms"] == tpot, "tpot_ms")
        require(row["tpot_status"] == ("single" if count == 1 else None), "tpot_status")
    else:
        require(isinstance(row["error_class"], str) and bool(row["error_class"]), "error_class")
        require(row["tpot_ms"] is None and row["tpot_status"] is None, "failed request TPOT")


def validate_run(run, *, complete=True):
    for name in ("run_id", "method", "cfg_hash", "host_label", "profile", "requests_sha256"):
        require(isinstance(run[name], str) and bool(run[name]), name)
    require(type(run["simulated"]) is bool, "simulated")
    require(run["scope"] in ("smoke", "performance", "fixture"), "scope")
    require(run["cache"]["state"] in ("cold", "warm"), "cache.state")
    require(type(run["repeat"]) is int and run["repeat"] > 0, "repeat")
    require(type(run["retries"]) is int and run["retries"] >= 0, "retries")
    require(isinstance(run["order"], list) and bool(run["order"]), "order")
    require(isinstance(run["warmup_order"], list), "warmup_order")
    require(run["warmup_count"] == len(run["warmup_order"]), "warmup_count")
    require(timestamp(run["started_at"]), "started_at")
    if complete:
        window = [run[name] for name in ("started_at", "measurement_started_at", "measurement_ended_at", "ended_at")]
        require(all(map(timestamp, window)) and window == sorted(window), "run timestamps")
