import json
import sqlite3
import statistics
import sys
from math import floor, ceil
from collections import defaultdict
from pathlib import Path


def p95(values):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered)-1)*0.95
    lo, hi = floor(position), ceil(position)
    return ordered[lo] + (position-lo)*(ordered[hi]-ordered[lo])


def report(db):
    with sqlite3.connect(db) as con:
        data = dict(con.execute("select name, body from evidence"))
    spec = json.loads(data["spec.json"])
    cfg = spec["campaign"]
    corpus = json.loads(data["requests.json"])
    records = [json.loads(line) for line in data["result.ndjson"].splitlines()]
    baseline = {r["id"]:r["tokens"] for r in records if r["arm"]=="ar" and r["phase"]=="smoke"}
    groups = defaultdict(list)
    for r in records:
        groups[(r["phase"], r["arm"], r["rep"], r["rate"])].append(r)
    groups_expected = len(cfg["arms"])*(1+cfg["repeats"]+len(cfg["open_rate_fractions"]))
    if len(groups) != groups_expected:
        raise ValueError("Missing episodes")
    ref_rates = sorted({rate for phase,arm,rep,rate in groups if phase=="open"})
    if len(ref_rates) != len(cfg["open_rate_fractions"]):
        raise ValueError("Incomplete rate grid")
    for arm in cfg["arms"]:
        expected = [("smoke",arm,0,None)] + [("closed",arm,i,None) for i in range(cfg["repeats"])]
        expected += [("open",arm,0,r) for r in ref_rates]
        if any(key not in groups for key in expected):
            raise ValueError(f"Incomplete pairing for {arm}")
    episodes = []
    for (phase, arm, rep, rate), rows in groups.items():
        split = "smoke" if phase == "smoke" else "matrix"
        if [r["id"] for r in rows] != [r["id"] for r in corpus[split]]:
            raise ValueError("Request coverage mismatch")
        verified = accepted = rounds = truncated = tokens = 0
        ttft, tpot = [], []
        good_interactive = good_batch = 0
        for r in rows:
            n = len(r["tokens"])
            tokens += n
            if phase == "smoke" and r["tokens"] != baseline[r["id"]]:
                raise ValueError(f"Greedy mismatch {arm}/{r['id']}: {r['tokens']} vs {baseline[r['id']]}")
            if phase != "smoke" and n != cfg["output_cap"]:
                raise ValueError("Incomplete sampled output")
            arrival = r["arrival_s"]
            ttft.append(1000*(r["dispatch"]-r["arrived"]+arrival[0]))
            if n>1:
                tpot.append(1000*(arrival[-1]-arrival[0])/(n-1))
                good_interactive += ttft[-1] <= 500 and tpot[-1] <= 50
                good_batch += ttft[-1] <= 2000 and tpot[-1] <= 100
            if arm == "ar":
                if r["rounds"] is not None:
                    raise ValueError("Unexpected AR counters")
                continue
            emitted = 1
            for turn in r["rounds"]:
                a,v,t = (turn[k] for k in ("accepted","verified","truncated"))
                if not (0 <= a <= v <= cfg["block"] and 0 <= t <= a+1):
                    raise ValueError("Invalid verification counters")
                emitted += a+1-t
                rounds += 1
                accepted += a
                verified += v
                truncated += t
            if emitted != n:
                raise ValueError("Per-request counter residual")
        window = rows[-1]["end"] - rows[0]["arrived"]
        episodes.append(dict(phase=phase,arm=arm,repeat=rep,rate=rate,requests=len(rows),tokens=tokens,
                             tokens_s=tokens/window,ttft_p50_ms=statistics.median(ttft),
                             ttft_p95_ms=p95(ttft), tpot_p95_ms=p95(tpot),
                             interactive_goodput=good_interactive/window, batch_goodput=good_batch/window,
                             tpot_p50_ms=statistics.median(tpot) if tpot else None,
                             peak_allocated_bytes=max(r["peak_allocated"] for r in rows),
                             speculation=None if arm=="ar" else dict(rounds=rounds,verified=verified,accepted=accepted,
                             truncated=truncated,residual=0,acceptance=accepted/verified if verified else None)))
    return json.dumps(dict(commit=spec["git"],digests=json.loads(data["digests.json"]),training=json.loads(data["training.json"]),
                      replay=json.loads(data["replay.json"]),greedy_prompts=len(baseline),requests=len(records),episodes=episodes,
                      verdict="small rehearsal passed",winner="insufficient evidence"),sort_keys=True,indent=2)+"\n"


if __name__ == "__main__":
    sys.stdout.write(report(Path(sys.argv[1])))
