"""Request-weighted timing and per-position verification counters."""
from math import ceil, floor, isfinite
from statistics import mean, median


def ratio(n, d):
    return n/d if d else None


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered)-1)*q
    lo, hi = floor(pos), ceil(pos)
    return ordered[lo] + (pos-lo)*(ordered[hi]-ordered[lo])


def drift(arrivals):
    """OLS arrival(ms) vs token index, and mean ITL in three index bands."""
    n = len(arrivals)
    if n < 2:
        return [None]*4
    center = (n-1)/2
    slope = sum((i-center)*(t-arrivals[0]) for i,t in enumerate(arrivals)) / sum((i-center)**2 for i in range(n))
    bands = [[], [], []]
    for i in range(n-1):
        midpoint = (i+0.5)/(n-1)
        band = 0 if midpoint < .25 else 2 if midpoint >= .75 else 1
        bands[band].append(1000*(arrivals[i+1]-arrivals[i]))
    return [slope*1e6, *(mean(b) if b else None for b in bands)]


def episode(key, rows, cfg):
    phase, arm, rep, rate = key
    ttft, tpot, drifts = [], [], []
    good = dict.fromkeys(cfg["slo_ms"], 0)
    cap = cfg["output_cap"]
    positions = [dict(k=i+1,sent=0,eligible=0,accepted=0) for i in range(cfg["block"])]
    tokens = rounds = accepted = verified = truncated = decode_steps = 0
    decode_s = draft_s = verify_s = 0.0
    for r in rows:
        n = len(r["tokens"])
        times = r["arrival_s"]
        if not 0 < n <= cap or (phase != "smoke" and n != cap):
            raise ValueError("Output cap mismatch")
        if len(times) != n or times != sorted(times) or any(t < 0 or not isfinite(t) for t in times):
            raise ValueError("Invalid token arrivals")
        tokens += n
        ttft.append(1000*(r["dispatch"]-r["arrived"]+times[0]))
        drifts.append(drift(times))
        if n > 1:
            decode_steps += n-1
            decode_s += times[-1]-times[0]
            tpot.append(1000*(times[-1]-times[0])/(n-1))
            for tier,slo in cfg["slo_ms"].items():
                good[tier] += ttft[-1] <= slo["ttft"] and tpot[-1] <= slo["tpot"]
        if arm == "ar":
            if r["rounds"] is not None:
                raise ValueError("Unexpected AR counters")
            continue
        emitted = 1
        for turn in r["rounds"]:
            a,v,t = (turn[k] for k in ("accepted","verified","truncated"))
            if not (0 <= a <= v == len(turn["proposals"]) <= cfg["block"] and 0 <= t <= a+1):
                raise ValueError("Invalid verification counters")
            for i in range(v):
                positions[i]["sent"] += 1
                positions[i]["eligible"] += i <= a
                positions[i]["accepted"] += i < a
            rounds += 1
            accepted += a
            verified += v
            truncated += t
            emitted += a+1-t
            draft_s += turn["draft_s"]
            verify_s += turn["verify_s"]
        if emitted != n:
            raise ValueError("Per-request counter residual")
    for p in positions:
        p["conditional_acceptance"] = ratio(p["accepted"], p["eligible"])
    window = max(r["end"] for r in rows) - min(r["arrived"] for r in rows)
    if not window > 0:
        raise ValueError("Empty measurement window")
    drift_keys = ("arrival_slope_ms_per_1000_tokens","early_ms_per_token","middle_ms_per_token","late_ms_per_token")
    sitting_ids = {r.get("sitting") for r in rows}
    if len(sitting_ids) != 1:
        raise ValueError("Mixed sittings within episode")
    return dict(phase=phase, arm=arm, repeat=rep, rate=rate, sitting=sitting_ids.pop(),
                requests=len(rows), tokens=tokens, tokens_s=tokens/window, single_token_requests=len(rows)-len(tpot),
                ttft_p50_ms=median(ttft), ttft_p95_ms=quantile(ttft,.95),
                tpot_p50_ms=quantile(tpot,.5), tpot_p95_ms=quantile(tpot,.95),
                tpot_drift_request_medians=dict(zip(drift_keys,[quantile([v for v in band if v is not None],.5) for band in zip(*drifts)])),
                **{tier+"_goodput":count/window for tier,count in good.items()},
                ar_step_s=ratio(decode_s,decode_steps) if arm=="ar" else None,
                peak_allocated_bytes=max(r["peak_allocated"] for r in rows),
                speculation=None if arm=="ar" else dict(rounds=rounds,verified=verified,accepted=accepted,
                truncated=truncated,residual=0,acceptance=ratio(accepted,verified),mean_accepted_length=ratio(accepted,rounds),
                positions=positions,draft_s=draft_s,verify_s=verify_s,draft_share=ratio(draft_s,draft_s+verify_s)))
