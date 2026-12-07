"""Metric calculations for successful measured requests and normalized counters."""
from itertools import product
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / sub) for sub in ("tools", "client", "adapters")]
from assert_logs import check
from base import parse_counters
from canonical import read_json
from journal import read_rows
from preflight import validate

NA = "n/a"
MISSING = "未采集"


def quantile(values, percentile):
    if not values:
        return None
    values = sorted(values)
    lower, remainder = divmod(percentile * (len(values) - 1), 100)
    if remainder == 0:
        return values[lower]
    return values[lower] + (values[lower + 1] - values[lower]) * remainder / 100


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def load_slo(path):
    settings = read_json(path)
    thresholds = [settings[name] for name in ("ttft_ms", "tpot_ms")]
    if any(value is not None and not positive(value) for value in thresholds):
        raise ValueError(f"{path}: SLO thresholds must be positive or null")
    if (thresholds[0] is None) != (thresholds[1] is None):
        raise ValueError(f"{path}: set both SLO thresholds or leave both null")
    for name in ("ttft_ms", "tpot_ms"):
        axis = settings["scan"][name]
        if not axis or not all(map(positive, axis)) or len(axis) != len(set(axis)):
            raise ValueError(f"{path}: scan.{name} requires unique positive thresholds")
    return settings


def stream_metrics(rows, window, settings):
    measure = [row for row in rows if row["phase"] == "measure"]
    ok = [row for row in measure if row["status"] == "ok"]
    ttft, tpot, pairs = [], [], []
    for row in ok:
        first, last, tokens = row["first_token_at"], row["last_token_at"], row["output_tokens"]
        if first is None:
            continue
        first_ms = (first - row["sent_at"]) * 1000
        ttft.append(first_ms)
        if tokens > 1:
            per_token_ms = (last - first) * 1000 / (tokens - 1)
            tpot.append(per_token_ms)
            pairs.append((first_ms, per_token_ms))

    def goodput(first_limit, per_token_limit):
        passing = sum(first <= first_limit and per_token <= per_token_limit for first, per_token in pairs)
        return passing / window if window > 0 else None

    fixed = settings["ttft_ms"], settings["tpot_ms"]
    total_tokens = sum(row["output_tokens"] for row in ok)
    return {
        "attempts": len(measure), "success": len(ok), "failed": len(measure) - len(ok),
        **{status: sum(row["status"] == status for row in measure)
           for status in ("timeout", "interrupted", "cancelled", "error")},
        "single": sum(row["output_tokens"] == 1 for row in ok),
        "stream_blocks_fallback": sum(row["token_count_source"] == "stream_blocks" for row in ok),
        "window_s": window, "output_tokens": total_tokens,
        "output_tok_s": total_tokens / window if window > 0 else None,
        "ttft_p50_ms": quantile(ttft, 50), "ttft_p95_ms": quantile(ttft, 95),
        "tpot_p50_ms": quantile(tpot, 50), "tpot_p95_ms": quantile(tpot, 95),
        "goodput_req_s": None if fixed[0] is None else goodput(*fixed),
        "scan": [{"ttft_limit_ms": first, "tpot_limit_ms": per_token,
                  "goodput_req_s": goodput(first, per_token)}
                 for first, per_token in product(sorted(settings["scan"]["ttft_ms"]),
                                                 sorted(settings["scan"]["tpot_ms"]))],
    }


def divide(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def server_metrics(path, meta):
    speculative = meta["method"] != "ar"
    raw = {}
    if path.exists():
        validate(path, HERE / "server.json")
        raw = read_json(path)
        if raw["run_id"] != meta["run_id"] or raw["simulated"] is not meta["simulated"]:
            raise ValueError(f"{path}: run_id or simulated marker mismatches client log")
    normalized = parse_counters(raw, speculative)
    fields = {key: normalized[key] for key in (
        "gpu_peak_gib", "draft_ms", "verify_ms", "num_rounds", "num_proposed",
        "num_verified", "num_accepted", "positions"
    )}
    for name in ("acceptance_rate", "mean_acceptance_length", "draft_overhead_share"):
        fields[name] = None
    if speculative:
        fields["acceptance_rate"] = divide(fields["num_accepted"], fields["num_verified"])
        fields["mean_acceptance_length"] = divide(fields["num_accepted"], fields["num_rounds"])
        draft, verify = fields["draft_ms"], fields["verify_ms"]
        if draft is not None and verify is not None and fields["num_rounds"] is not None:
            fields["draft_overhead_share"] = divide(draft, draft + verify)
        if fields["positions"] is not None:
            fields["positions"] = [
                {"position": index, "sent": sent, "eligible": eligible, "accepted": accepted,
                 "conditional_acceptance": divide(accepted, eligible)}
                for index, (sent, eligible, accepted) in enumerate(fields["positions"], 1)
            ]
    else:
        fields.update({key: NA for key in fields if key != "gpu_peak_gib"})
    return fields


def read_run(directory, settings):
    check(directory)
    meta = read_json(directory / "run.json")
    rows = read_rows(directory / "requests.jsonl")
    window = meta["measurement_ended_at"] - meta["measurement_started_at"]
    return {
        **{key: meta[key] for key in ("run_id", "method", "cfg_hash", "simulated", "scope", "repeat",
                                      "profile", "target_revision", "host_label", "requests_sha256")},
        "cell_id": meta["cell"]["cell_id"] if meta["cell"] is not None else None,
        "cache": meta["cache"]["state"],
        "client": stream_metrics(rows, window, settings),
        "server": server_metrics(directory / "server.json", meta),
    }
