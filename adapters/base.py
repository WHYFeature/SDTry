import math

COUNTERS = {
    "gpu_peak_gib": "gpu_peak_gib",
    "draft_ms": "draft_ms",
    "verify_ms": "verify_ms",
    "num_rounds": "num_drafts",
    "num_proposed": "num_proposed",
    "num_verified": "num_draft_tokens",
    "num_accepted": "num_accepted_tokens",
    "positions": "positions",
}

def require_number(field, value, integer=False):
    if type(value) not in ((int,) if integer else (int, float)) or (type(value) is float and not math.isfinite(value)) or value < 0:
        raise ValueError(f"{field}: expected nonnegative {'integer' if integer else 'number'}")

def parse_counters(server_json, speculative):
    """Normalize one run's counters. A native scheduler export must declare its source."""
    if not isinstance(server_json, dict):
        raise ValueError("server counters must be an object")
    source = server_json.get("source", "normalized")
    if source not in {"normalized", "vllm-0.31.0-scheduler"}:
        raise ValueError(f"server counters: unsupported source {source}")
    results = {key: server_json.get(raw if source == "vllm-0.31.0-scheduler" else key)
               for key, raw in COUNTERS.items()}
    for key in ("run_id", "simulated"):
        if key in server_json:
            results[key] = server_json[key]
    if "run_id" in results and (not isinstance(results["run_id"], str) or not results["run_id"]):
        raise ValueError("run_id: expected a nonempty string")
    if "simulated" in results and type(results["simulated"]) is not bool:
        raise ValueError("simulated: expected a boolean")
    gpu = results["gpu_peak_gib"]
    if gpu is not None:
        if not isinstance(gpu, list):
            raise ValueError("gpu_peak_gib: expected a list")
        for peak in gpu:
            require_number("gpu_peak_gib", peak)
    if not speculative:
        return {key: value if key in {"gpu_peak_gib", "run_id", "simulated"} else None
                for key, value in results.items()}
    for key in ("draft_ms", "verify_ms", "num_rounds", "num_proposed", "num_verified", "num_accepted"):
        if results[key] is not None:
            require_number(key, results[key], integer=key.startswith("num_"))
    verified, proposed, accepted = (results[key] for key in ("num_verified", "num_proposed", "num_accepted"))
    if (verified is not None and proposed is not None and verified > proposed) or (
        verified is not None and accepted is not None and accepted > verified
    ):
        raise ValueError("expected num_accepted <= num_verified <= num_proposed when present")
    positions = results["positions"]
    if positions is not None:
        if not isinstance(positions, list):
            raise ValueError("positions: expected a list")
        for index, counters in enumerate(positions, 1):
            if not isinstance(counters, list) or len(counters) != 3:
                raise ValueError(f"positions[{index}]: expected [sent, prefix_all_accepted_rounds, accepted]")
            for value in counters:
                require_number(f"positions[{index}]", value, integer=True)
            sent, prefix, taken = counters
            if not taken <= prefix <= sent or (results["num_rounds"] is not None and sent > results["num_rounds"]):
                raise ValueError(f"positions[{index}]: invalid sent, eligible-prefix or accepted count")
        if verified is not None and sum(values[0] for values in positions) != verified:
            raise ValueError("positions: sent sum differs from num_verified")
        if accepted is not None and sum(values[2] for values in positions) != accepted:
            raise ValueError("positions: accepted sum differs from num_accepted")
    return results
