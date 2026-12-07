"""CPU acceptance checks. No weights, network, or CUDA required."""
import asyncio
from pathlib import Path
import tempfile
from unittest.mock import patch

from experiment import manifest, manifest_hash, compare, run, check, read_rows
from counters import K, SIZE, normalize
from settings import ROOT
from mock_server import serving
from report import build_report, check_expected, load_slo
from metrics import stream_metrics


def checks():
    for directory in sorted((ROOT / "metrics/fixtures").glob("case*")):
        report = build_report([directory], load_slo(directory / "slo.json"))
        check_expected(report, directory / "expected.json")
    before = [0] * (SIZE // 8)
    before[2 * (K + 1) + 1] = 1  # warm-up
    after = before.copy()
    after[2 * (K + 1) + 1] += 1
    after[3 * (K + 1) + 2] += 1
    result = normalize(before, after)
    assert result["positions"][:3] == [[2, 2, 2], [2, 2, 1], [1, 1, 0]]
    assert (result["num_rounds"], result["num_verified"], result["num_accepted"]) == (2, 5, 3)
    with serving() as endpoint, tempfile.TemporaryDirectory() as tmp:
        dirs = [Path(tmp) / mode for mode in ("ar", "dflash")]
        rows = [dict(id="example", messages=[dict(role="user", content="test")])]
        machine = dict(node="cpu", image="fixture", driver="fixture", gpu="fixture")
        # Exercise the actual client over TCP. Only the frozen input loader is substituted.
        with patch("client.workload", return_value=rows), patch("compare_tokens.workload", return_value=rows):
            for idx, directory in enumerate(dirs):
                cfg = manifest(bool(idx), False, "greedy", machine)
                cfg["simulated"] = True
                cfg["cfg_hash"] = manifest_hash(cfg)
                asyncio.run(run(cfg, endpoint, directory, cases={"example": "single_token"}))
                check(directory)
            assert compare(*dirs)["full_equal"] == 1
            records = read_rows(dirs[1] / "requests.jsonl")
            data = stream_metrics(records, 1, load_slo(ROOT / "metrics/slo.json"))
            assert (data["single"], data["output_tokens"], data["tpot_p50_ms"]) == (1, 1, None)
            records[-1]["token_ids"][0] += 1
            from prepare import canonical
            (dirs[1] / "requests.jsonl").write_bytes(b"".join(canonical(r) + b"\n" for r in records))
            assert compare(*dirs)["differences"][0]["position_zero_based"] == 0
    print("PASS: main-experiment fixtures, warm-up exclusion, SSE replay, token alignment")


if __name__ == "__main__":
    checks()
