import json
import math
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from analysis.metrics import episode
from analysis.stats import paired, estimates, decide


def coverage(groups, cfg, corpus):
    expected = set()
    arms = cfg["arms"]
    rates = sorted({k[3] for k in groups if k[0]=="open" and k[3] is not None})
    for arm in arms:
        expected.add(("smoke",arm,0,None))
        expected.update(("closed",arm,i,None) for i in range(cfg["repeats"]))
        expected.update(("open",arm,0,rate) for rate in rates)
    missing = sorted(expected - groups.keys())
    unexpected = sorted(groups.keys()-expected)
    valid, partial = [], []
    for key,rows in groups.items():
        split = "smoke" if key[0]=="smoke" else "matrix"
        if key not in expected:
            continue
        if [r["id"] for r in rows] != [r["id"] for r in corpus[split]]:
            partial.append(key)
        else:
            valid.append(episode(key,rows,cfg))
    planned = len(arms)*(1+cfg["repeats"]+len(cfg["open_rate_fractions"]))
    return valid,dict(expected=planned,valid=len(valid),missing=missing,unexpected=unexpected,
                      partial=partial,common_rate_count=len(rates),expected_rate_count=len(cfg["open_rate_fractions"]))


def rounded(value):
    # Bound exported precision for byte-identical JSON across Python math implementations.
    if isinstance(value,float):
        return float(format(value,".12g"))
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    return value


def report(db):
    with closing(sqlite3.connect(db)) as con:
        data = dict(con.execute("select name, body from evidence"))
    spec = json.loads(data["spec.json"])
    cfg = spec["campaign"]
    corpus = json.loads(data["requests.json"])
    records = [json.loads(line) for line in data["result.ndjson"].splitlines()]
    groups = defaultdict(list)
    for r in records:
        groups[r["phase"],r["arm"],r["rep"],r["rate"]].append(r)
    episodes,grid = coverage(groups,cfg,corpus)
    smoke = [r for r in records if r["phase"]=="smoke"]
    ar = {r["id"]:r["tokens"] for r in smoke if r["arm"]=="ar"}
    mismatches = []
    for row in smoke:
        observed = row["tokens"]
        expected = ar.get(row["id"],[])
        if observed != expected:
            pos = next((i for i,(x,y) in enumerate(zip(observed,expected)) if x!=y),min(len(observed),len(expected)))
            mismatches.append(dict(id=row["id"],arm=row["arm"],position=pos,
                                   actual=next(iter(observed[pos:]),None),ar=next(iter(expected[pos:]),None)))
    replay = json.loads(data["replay.json"])
    replay_rows = [r for r in smoke if r["arm"]=="trained" and r["id"] in replay["requests"]]
    replay_turns = [t for r in replay_rows for t in r["rounds"]]
    training = json.loads(data["training.json"])
    checks = dict(coverage=(grid["valid"]==grid["expected"] and not any(grid[k] for k in ("missing","partial","unexpected"))
                            and grid["common_rate_count"]==grid["expected_rate_count"]),
                  greedy=bool(ar) and not mismatches,
                  training=math.isfinite(training["last_sample_kl"]) and 0<training["grad_norm"]<math.inf,
                  replay=(bool(replay_turns) and len(replay_rows)==len(replay["requests"])
                          and replay["rounds"]==len(replay_turns) and all(
                              sum(t[k] for t in replay_turns)==replay[k] for k in ("accepted","verified"))))
    pairs = paired(episodes,cfg)
    absolute,effects = estimates(episodes,pairs,cfg)
    complete = all(checks.values())
    winner,decision = decide(complete,episodes,pairs,effects,absolute,cfg)
    closed = [e for e in episodes if e["phase"]=="closed"]
    lower_rate = min((e["tokens_s"]/cfg["output_cap"] for e in closed),default=None)
    result = dict(schema_version=2,commit=spec["git"], scope=spec["scope"],slo_ms=cfg["slo_ms"],
                  protocol_annotation="retrospective" if spec["historical_protocol_annotation"] else "campaign",
                  evidence=dict(path="../../evidence/"+spec["run_id"],members=json.loads(data["digests.json"])),
                  digests=spec["source_digests"],training=training,replay=replay,checks=checks,coverage=grid,
                  greedy_prompts=len(ar),smoke_output_cap=cfg["output_cap"],greedy_mismatches=mismatches,
                  ar_smoke_at_cap=sum(len(v)==cfg["output_cap"] for v in ar.values()),
                  requests=len(records),episodes=episodes,closed_repeat_summaries=absolute,
                  closed_paired_summaries=effects,paired_comparisons=pairs,
                  lower_load_grid=dict(reference_req_s=lower_rate,fractions=cfg["open_rate_fractions"],
                                       observed_req_s=sorted({e["rate"] for e in episodes if e["phase"]=="open"})),
                  statistics=dict(**cfg["statistics"],seed=cfg["seed"],unit=cfg["scope"]["repeat_unit"],
                                  bootstrap="percentile CI for median; resample paired repeat effects",
                                  holm="one-sided exact paired sign tests over all arm x endpoint comparisons"),
                  decision=decision,verdict="small rehearsal passed" if complete else "incomplete",winner=winner)
    return json.dumps(rounded(result),sort_keys=True,indent=2,allow_nan=False)+"\n"


if __name__ == "__main__":
    sys.stdout.buffer.write(report(Path(sys.argv[1])).encode())
