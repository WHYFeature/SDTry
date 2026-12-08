"""Pair within workload and repeat before estimating effects."""
import math
import random
from statistics import median, stdev

from analysis.metrics import quantile, ratio


def summary(values, cfg):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    rng = random.Random(cfg["seed"])
    policy = cfg["statistics"]
    n = len(vals)
    dist = []
    if n >= policy["min_repeats"]:
        for _ in range(policy["bootstrap_draws"]):
            dist.append(median(rng.choices(vals, k=n)))
    tail = (1-policy["confidence"])/2
    q1, q3 = quantile(vals,.25), quantile(vals,.75)
    cv = ratio(stdev(vals), abs(sum(vals)/n)) if n > 1 else None
    return dict(n=n, median=median(vals), q1=q1, q3=q3, iqr=q3-q1,
                ci=[quantile(dist,tail),quantile(dist,1-tail)] if dist else None,
                cv=cv, unstable=cv is not None and cv > policy["cv_limit"])


def paired(episodes, cfg):
    lookup = {(e["phase"],e["arm"],e["repeat"],e["rate"]):e for e in episodes}
    pairs = []
    for e in episodes:
        if e["arm"]=="ar" or e["phase"]=="smoke":
            continue
        ar = lookup.get((e["phase"],"ar",e["repeat"],e["rate"]))
        if ar is None:
            continue
        gain = e["tokens_s"]/ar["tokens_s"]
        tpot = e["tpot_p50_ms"]
        reduction = 1-tpot/ar["tpot_p50_ms"] if tpot is not None and ar["tpot_p50_ms"] else None
        model = None
        s = e["speculation"]
        if e["phase"]=="closed" and cfg["concurrency"]==1 and s["rounds"] and ar["ar_step_s"]:
            t = ar["ar_step_s"]
            d, v = (s[name]/s["rounds"] for name in ("draft_s","verify_s"))
            if d+v>0:
                pred = (1+s["mean_accepted_length"])*t/(d+v)
                error = abs(pred/gain-1)
                model = dict(ar_step_s=t,draft_per_round_s=d,verify_per_round_s=v,c=v/t,r=d/t,
                             predicted_speedup=pred,observed_speedup=gain,relative_error=error,
                             suspect=error>cfg["statistics"]["speed_model_tolerance"])
        pairs.append(dict(phase=e["phase"],arm=e["arm"],repeat=e["repeat"],rate=e["rate"],
                          throughput_ratio=gain,tpot_reduction=reduction,speed_model=model))
    return pairs


def sign_p(values, null):
    diffs = [v-null for v in values if v is not None and v != null]
    n, positive = len(diffs), sum(x>0 for x in diffs)
    return sum(math.comb(n,k) for k in range(positive,n+1))/2**n


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    previous, adjusted = 0, {}
    for i,key in enumerate(ordered):
        previous = max(previous, min(1,(len(ordered)-i)*pvalues[key]))
        adjusted[key] = previous
    return adjusted


def estimates(episodes, pairs, cfg):
    absolute, effects, tests = {}, {}, {}
    for arm in cfg["arms"]:
        rows = [e for e in episodes if e["arm"]==arm and e["phase"]=="closed"]
        absolute[arm] = {k:summary([r[k] for r in rows],cfg) for k in
                         ("tokens_s","tpot_p50_ms","ttft_p50_ms","peak_allocated_bytes","tpot_p95_ms","ttft_p95_ms")}
        for tier in cfg["slo_ms"]:
            key = tier+"_goodput"
            absolute[arm][key] = summary([r[key] for r in rows],cfg)
        if arm=="ar":
            continue
        for key in ("mean_accepted_length","acceptance","draft_share"):
            absolute[arm][key] = summary([r["speculation"][key] for r in rows],cfg)
        group = [p for p in pairs if p["arm"]==arm and p["phase"]=="closed"]
        effects[arm] = {}
        for key,null in [("throughput_ratio",1),("tpot_reduction",0)]:
            values = [p[key] for p in group]
            effects[arm][key] = summary(values,cfg)
            tests[arm,key] = sign_p(values,null)
    for (arm,key),p in holm(tests).items():
        effects[arm].setdefault("holm_p",{})[key] = p
    return absolute,effects


def decide(complete, episodes, pairs, effects, absolute, cfg):
    """Within the registered single cohort only. Ties remain unresolved."""
    reasons, winners, inferior = {}, [], []
    policy = cfg["statistics"]
    for arm, effect in effects.items():
        rejected = []
        group = [p for p in pairs if p["phase"]=="closed" and p["arm"]==arm]
        repeat_counts = []
        for name in ("ar",arm):
            rows = [e for e in episodes if e["phase"]=="closed" and e["arm"]==name]
            repeat_counts.append(len({e["sitting"] for e in rows if e["sitting"] is not None}))
        if not complete:
            rejected.append("incomplete rehearsal")
        if cfg["scope"]["repeat_unit"] != "independent_sitting" or min(repeat_counts)<policy["min_repeats"]:
            rejected.append("insufficient independent sittings")
        if any(not p["speed_model"] or p["speed_model"]["suspect"] for p in group):
            rejected.append("speed model needs investigation")
        unstable = any(absolute[name][k] and absolute[name][k]["unstable"] for name in ("ar",arm)
                       for k in ("tokens_s","tpot_p50_ms"))
        if unstable and len(group)<policy["unstable_repeats"]:
            rejected.append("additional paired repeats required")
        metrics = [(effect["throughput_ratio"],1),(effect["tpot_reduction"],0)]
        if any(not m or not m["ci"] for m,_ in metrics):
            rejected.append("insufficient paired observations")
        if not rejected:
            if all(m["ci"][0]>null for m,null in metrics) and max(effect["holm_p"].values()) <= 1-policy["confidence"]:
                winners.append(arm)
            elif all(m["ci"][1]<=null for m,null in metrics):
                inferior.append(arm)
            else:
                rejected.append("paired primary endpoints inconclusive")
        reasons[arm] = rejected
    if len(winners)==1 and len(winners)+len(inferior)==len(effects):
        winner = winners[0]
    elif effects and len(inferior)==len(effects):
        winner = "no demonstrated advantage"
    else:
        winner = "insufficient evidence"
    return winner, dict(scope="registered closed-loop rehearsal cohort",outperform_ar=winners,
                        no_advantage=inferior,reasons=reasons,
                        multiple_qualifiers_require_followup=len(winners)>1)
