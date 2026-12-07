"""Rebuild metrics.json and comparison.md byte for byte from complete run logs."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from metrics import HERE, MISSING, load_slo, read_run
from canonical import read_json, write_json

REPEAT_METRICS = ("ttft_p50_ms", "tpot_p50_ms", "output_tok_s", "goodput_req_s")
REPEAT_KEYS = ("method", "scope", "cell_id", "cache", "profile", "cfg_hash",
               "host_label", "target_revision", "requests_sha256")


def summarize_repeats(runs):
    groups = defaultdict(list)
    for run in runs:
        group = tuple(run[key] for key in REPEAT_KEYS)
        groups[group].append(run)
    summaries = []
    for group, repeats in groups.items():
        if len({run["repeat"] for run in repeats}) != len(repeats):
            raise ValueError(f"duplicate repeat number for {group}")
        if repeats[0]["scope"] != "performance":
            continue
        stats = {}
        for name in REPEAT_METRICS:
            observations = [(run["run_id"], run["client"][name]) for run in repeats
                            if run["client"][name] is not None]
            if not observations:
                continue
            values = [value for _, value in observations]
            center = median(values)
            width = max(center * 0.10, 1e-12)
            start = min(values)
            bins = defaultdict(list)
            for value in values:
                bins[int((value - start) / width)].append(value)
            most = max(map(len, bins.values()))
            intervals = [[min(bucket), max(bucket)] for _, bucket in sorted(bins.items())
                         if len(bucket) == most]
            stats[name] = {
                "median": center, "modal_intervals": intervals,
                "unstable": max(values) - min(values) > center * 0.10,
                "outlier_run_ids": [run_id for run_id, value in observations
                                    if abs(value - center) > center * 0.10],
            }
        summaries.append({**dict(zip(REPEAT_KEYS, group)), "count": len(repeats),
                          "enough_repeats": len(repeats) >= 3, "metrics": stats})
    return summaries


def build_report(dirs, settings):
    runs = sorted((read_run(directory, settings) for directory in dirs),
                  key=lambda run: (run["scope"], run["cell_id"] or "", run["cache"],
                                   run["profile"], run["method"], run["repeat"], run["run_id"]))
    if not runs:
        raise ValueError("at least one run is required")
    flags = {run["simulated"] for run in runs}
    if len(flags) != 1:
        raise ValueError("simulated and real runs require separate reports")
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError("duplicate run_id in report")
    return {"simulated": flags.pop(), "slo": settings, "runs": runs,
            "repeats": summarize_repeats(runs)}


def display(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (tuple, list)):
        return ", ".join(display(item) for item in value) or "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(display, values)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def render_report(report):
    runs = report["runs"]
    stats = runs[0]["client"]
    client_fields = [key for key in stats if key != "scan"]
    summaries = [[run["run_id"], run["cell_id"], run["cache"], run["repeat"],
                  *(run["client"][key] for key in client_fields)] for run in runs]

    def server_value(run, key):
        value = run["server"][key]
        count = {"acceptance_rate": "num_verified", "mean_acceptance_length": "num_rounds"}.get(key)
        if value is None and count and run["server"][count] == 0:
            return "—"
        return MISSING if value is None else value

    server_fields = [key for key in runs[0]["server"] if key != "positions"]
    servers = [[run["run_id"], *(server_value(run, key) for key in server_fields)] for run in runs]
    positions = []
    scan_rows = []
    for run in runs:
        for scan in run["client"]["scan"]:
            scan_rows.append([run["run_id"], scan["ttft_limit_ms"], scan["tpot_limit_ms"],
                              scan["goodput_req_s"]])
        value = run["server"]["positions"]
        if isinstance(value, list) and value:
            positions.extend([run["run_id"], row["position"], row["sent"], row["eligible"],
                              row["accepted"], row["conditional_acceptance"]] for row in value)
        else:
            positions.append([run["run_id"], server_value(run, "positions") or "—", None,
                              None, None, None])
    repeat_rows = [[summary["method"], summary["cell_id"], summary["cache"], summary["profile"],
                    summary["count"], summary["enough_repeats"], name, item["median"],
                    " / ".join(f"[{display(a)}, {display(b)}]" for a, b in item["modal_intervals"]),
                    item["unstable"], item["outlier_run_ids"]]
                   for summary in report["repeats"] for name, item in summary["metrics"].items()]
    simulated = str(report["simulated"]).lower()
    return "\n\n".join([
        "# 对照报告", f"`simulated: {simulated}`", "## 客户端指标",
        table(["run_id", "负载格", "缓存", "重复", *client_fields], summaries),
        "## 服务端指标", table(["run_id", *server_fields], servers),
        "## 第 k 位条件接受率",
        table(["run_id", "位置", "送验", "符合前缀条件", "接受", "条件接受率"], positions),
        "## SLO 门限扫描", table(["run_id", "TTFT ms", "TPOT ms", "goodput 请求/s"], scan_rows),
        "## 重复统计",
        table(["方法", "负载格", "缓存", "采样", "重复数", "至少三次", "指标", "中位数",
               "众数区间", "不稳定", "偏离中位数的运行"], repeat_rows),
    ]) + "\n"


def check_expected(report, path):
    expected = read_json(path)
    for address, value in expected.items():
        result = report
        for key in address.split("."):
            result = result[int(key)] if isinstance(result, list) else result[key]
        if result != value:
            raise ValueError(f"{path}: {address} expected {value!r}, got {result!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--slo", type=Path)
    parser.add_argument("--expect", action="store_true")
    args = parser.parse_args()
    if not args.out and not args.expect:
        parser.error("a destination (--out) or fixture assertion (--expect) is required")
    if args.expect and len(args.runs) != 1:
        parser.error("--expect requires exactly one fixture")
    settings_path = args.slo or (args.runs[0] / "slo.json" if args.expect else HERE / "slo.json")
    try:
        report = build_report(args.runs, load_slo(settings_path))
        if args.expect:
            check_expected(report, args.runs[0] / "expected.json")
        if args.out:
            write_json(args.out / "metrics.json", report)
            (args.out / "comparison.md").write_bytes(render_report(report).encode("utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{len(args.runs)} run(s): report validated")


if __name__ == "__main__":
    main()
