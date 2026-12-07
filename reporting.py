"""Rebuild all published measurements from the accepted pairs in status.json."""
import argparse
from pathlib import Path
import sys

from settings import ROOT
for folder in ("metrics", "tools"):
    sys.path.insert(0, str(ROOT / folder))
from report import build_report, load_slo, render_report, table
from canonical import read_json, write_json
from journal import read_rows


def ratio(value, reference):
    return value / reference if reference else None


def rebuild(out):
    state = read_json(out / "status.json")
    pairs = [out / name for name in state["accepted_pairs"]]
    dirs = [pair / method for pair in pairs for method in ("ar", "dflash")]
    report = build_report(dirs, load_slo(ROOT / "metrics/slo.json"))
    manifest_path = dirs[0] / "manifest.json"
    workload = read_json(manifest_path).get("workload", "main") if manifest_path.exists() else "unknown"
    report["workload"] = workload
    by_id = {r["run_id"]: r for r in report["runs"]}
    rows, report["pairs"] = [], []
    for pair in pairs:
        ar, draft = [by_id[read_json(pair / m / "run.json")["run_id"]] for m in ("ar", "dflash")]
        a, d = ar["client"], draft["client"]
        if not ar["cell_id"]:
            continue
        tpot = ratio(d["tpot_p50_ms"], a["tpot_p50_ms"])
        gain = None if tpot is None else 1 - tpot
        speed = ratio(d["output_tok_s"], a["output_tok_s"])
        scan = [dict(ttft_limit_ms=x["ttft_limit_ms"], tpot_limit_ms=x["tpot_limit_ms"],
                     ratio=ratio(y["goodput_req_s"], x["goodput_req_s"]))
                for x, y in zip(a["scan"], d["scan"], strict=True)]
        report["pairs"].append(dict(pair=pair.name, ar=ar["run_id"], dflash=draft["run_id"],
                                    tpot_reduction=gain, throughput_ratio=speed, goodput_scan=scan))
        rows.append([pair.name, gain, speed, draft["server"]["mean_acceptance_length"]])
    first = next(r for r in read_rows(dirs[0] / "requests.jsonl") if r["phase"] == "measure")
    report["first_ttft"] = dict(run_id=first["run_id"], sample_id=first["sample_id"],
                                ms=1000 * (first["first_token_at"] - first["sent_at"]))
    report["input_mapping"] = {"math-2048-1024-c8": "math-8192-1024-c8"}
    markdown = render_report(report) + "\n## 配对收益\n\n" + table(
        ["配对", "TPOT P50 降幅（比例）", "吞吐倍率", "平均接受长度"], rows)
    write_json(out / "metrics.json", report)
    (out / "comparison.md").write_text(markdown + f"\n\n输入集：`{workload}`。\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    rebuild(parser.parse_args().result_directory)
