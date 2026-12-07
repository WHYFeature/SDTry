"""Run the single-node paired experiment inside the locked GPU container."""
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import httpx

from settings import ROOT, TARGET, TARGET_SHA, DRAFT, DRAFT_SHA, ENGINE, K, ENDPOINT, SD_SHA
from prepare import canonical, prepare_models
from counters import SIZE, normalize, snapshot

for folder in ("tools", "config", "client", "evaluation", "metrics"):
    sys.path.insert(0, str(ROOT / folder))
from client import run
from journal import read_rows
from canonical import read_json, write_json, sha256
from make_manifest import manifest_hash
from compare_tokens import compare
from assert_logs import check
from reporting import rebuild


def available_memory():
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("实验进程应只看到一张 GPU，请检查 GPU_ID 和 NVIDIA 运行环境")
    name = torch.cuda.get_device_name()
    free, total = torch.cuda.mem_get_info()
    budget = float(os.environ.get("SDTRY_GPU_FRACTION", "0.85"))
    if not 0 < budget < 1 or not torch.cuda.is_bf16_supported() or total < 22 * 2**30:
        raise RuntimeError(f"需要 BF16 和充足显存，预算 {budget:.0%} 另加 1 GiB 余量；当前 {name}, {free/2**30:.1f}/{total/2**30:.1f} GiB")
    if free < total * budget + 2**30:
        print(f"等待 {name} 显存，当前 {free/2**30:.2f} GiB，需要 {(total*budget)/2**30+1:.2f} GiB", flush=True)
        while free < total * budget + 2**30:
            time.sleep(30)
            free, total = torch.cuda.mem_get_info()
    return name, free, total, budget


def hardware():
    import torch
    name, free, total, budget = available_memory()
    left = torch.full((16, 16), 2, device="cuda", dtype=torch.bfloat16)
    right = torch.full_like(left, 3)
    if not ((left @ right) == 96).all().item():
        raise RuntimeError("GPU BF16 矩阵乘法自检失败")
    revision = os.environ["SDTRY_GIT"]
    if os.environ["SDTRY_IMAGE"].startswith("native-"):
        revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    return dict(gpu=name, free_bytes=free, total_bytes=total, gpu_memory_utilization=budget,
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__),
                cuda=torch.version.cuda, driver=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
                engine=ENGINE, node=os.environ["SDTRY_HOST"], image=os.environ["SDTRY_IMAGE"],
                git=revision, protocol_revision=SD_SHA)


@contextmanager
def service(directory, model_paths, draft, warm):
    available_memory()
    histogram = directory / "rounds.bin"
    histogram.write_bytes(bytes(SIZE))
    args = ["vllm", "serve", str(model_paths[0]), "--served-model-name", TARGET, "--host", "127.0.0.1",
            "--port", ENDPOINT.rsplit(":", 1)[1], "--dtype", "bfloat16", "--tensor-parallel-size", "1",
            "--max-model-len", "4096", "--max-num-seqs", "8", "--gpu-memory-utilization", os.environ.get("SDTRY_GPU_FRACTION", "0.85"),
            "--enforce-eager", "--attention-backend", "FLASH_ATTN", "--generation-config", "vllm",
            "--enable-prefix-caching" if warm else "--no-enable-prefix-caching"]
    if "SDTRY_KV_BYTES" in os.environ:
        args.extend(["--kv-cache-memory-bytes", str(int(os.environ["SDTRY_KV_BYTES"]))])
    if draft:
        args.extend(["--speculative-config", json.dumps(dict(method="dflash", model=str(model_paths[1]),
                                                             num_speculative_tokens=K))])
    write_json(directory / "argv.json", args)
    with (directory / "service.log").open("wb") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, "HF_HUB_OFFLINE": "1", "SDTRY_ROUNDS": str(histogram)})
        try:
            with httpx.Client(base_url=ENDPOINT, trust_env=False, timeout=10) as api:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"服务退出 {proc.returncode}，见 {directory}/service.log")
                    try:
                        response = api.get("/v1/models")
                        if response.is_success and TARGET in [v["id"] for v in response.json()["data"]]:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("服务启动超时")
                metrics = api.get("/metrics").raise_for_status().text
                cache = [line for line in metrics.splitlines() if line.startswith("vllm:cache_config_info{")]
                (directory / "cache-config.txt").write_text("\n".join(cache), encoding="utf8")
                if not any(f'enable_prefix_caching="{str(warm).lower()}"' in line.lower() for line in cache):
                    raise RuntimeError("服务缓存状态与本格配置不一致")
                yield api, histogram
        finally:
            # Also stop the engine children after an API-process crash.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


def manifest(draft, warm, profile, machine):
    common = read_json(ROOT / "config/common.json")
    data = dict(model=dict(repo_id=TARGET, revision=TARGET_SHA, tokenizer_revision=TARGET_SHA),
                drafter=dict(repo_id=DRAFT, revision=DRAFT_SHA, k=K) if draft else None,
                workload=os.environ.get("SDTRY_WORKLOAD", "main"), profile=profile,
                batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1",
                v2_model_runner=os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "auto"),
                mode="external:dflash" if draft else "ar", simulated=False,
                sampling=common["sampling_profiles"][profile], stop=common["stop"],
                chat_template_kwargs=common["chat_template_kwargs"], transport=common["transport"],
                cache=common["cache"]["warm" if warm else "cold"],
                hardware=dict(node=machine["node"], endpoint=ENDPOINT, concurrency_limit=8,
                              image=machine["image"], driver=machine["driver"], gpu=machine["gpu"]),
                requests_ref=dict(smoke="requests/smoke.jsonl", performance="requests/performance.jsonl"))
    data["cfg_hash"] = manifest_hash(data)
    return data


def verify_tokens(api, rows):
    for row in rows:
        response = api.post("/tokenize", json=dict(model=TARGET, messages=row["messages"],
                            add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False}))
        ids = response.raise_for_status().json()["tokens"]
        if sha256(canonical(ids)) != row["prompt_ids_sha256"]:
            raise RuntimeError(f"{row['id']} 服务端提示编码与冻结输入不同")


def run_side(out, model_paths, machine, draft, warm, cell, repeat):
    out.mkdir()
    profile = "stochastic" if cell else "greedy"
    config = manifest(draft, warm, profile, machine)
    write_json(out / "manifest.json", config)
    with service(out, model_paths, draft, warm) as (api, histogram):
        if not cell:
            for name in ("smoke", "performance"):
                verify_tokens(api, read_rows(ROOT / f"requests/{name}.jsonl"))
        def boundary(meta, stage):
            values = snapshot(histogram)
            write_json(out / f"rounds-{stage}.json", values)
            if stage == "before":
                sample = read_rows(out / "requests.jsonl")[0]
                if sample["status"] != "ok" or not sample["token_ids"] or len(sample["token_ids"]) != sample["output_tokens"]:
                    raise RuntimeError("预热未返回完整 token ID")
                if draft and not sum(values):
                    raise RuntimeError("预热未观察到真实 DFlash 验证轮")
            elif draft:
                counts = normalize(read_json(out / "rounds-before.json"), values)
                if not counts["num_verified"]:
                    raise RuntimeError("正式批缺少实际送验计数")
                write_json(out / "server.json", dict(run_id=meta["run_id"], simulated=False,
                           source="normalized", **counts))
        asyncio.run(run(config, ENDPOINT + "/v1/chat/completions", out, scope="performance" if cell else "smoke",
                        cell=cell, repeat=repeat, host_label=machine["node"], hook=boundary))
        check(out)
        rows = read_rows(out / "requests.jsonl")
        for row in rows:
            if (row["status"] != "ok" or not row["token_ids"] or len(row["token_ids"]) != row["output_tokens"]
                    or (cell and row["output_tokens"] != cell["max_tokens"])):
                raise RuntimeError(f"{row['sample_id']} 未完成预期输出，见请求日志")


def experiment(out, state):
    machine = hardware()
    write_json(out / "environment.json", machine)
    if "SDTRY_CACHE" in os.environ and machine["image"].startswith("native-"):
        shutil.copyfile(Path(os.environ["SDTRY_CACHE"]) / "native-packages.txt", out / "native-packages.txt")
    paths = prepare_models()
    shutil.copytree(ROOT / "requests", out / "requests")
    cells = read_json(ROOT / "requests/cells.json")
    schedule = [(None, False, 1)] + [(cell, warm, r) for cell in cells for warm in (False, True) for r in (1, 2, 3)]
    for cell, warm, repeat in schedule:
        label = f"{cell['cell_id'] if cell else 'smoke'}-{'warm' if warm else 'cold'}-r{repeat}"
        for attempt in (1, 2):
            pair = out / f"{label}-a{attempt}"
            pair.mkdir()
            state["current_pair"] = pair.name
            write_json(out / "status.json", state)
            print(f"运行 {pair.name}", flush=True)
            try:
                for method in ("ar", "dflash"):
                    run_side(pair / method, paths, machine, method == "dflash", warm, cell, repeat)
                if not cell:
                    alignment = compare(pair / "ar", pair / "dflash")
                    write_json(pair / "token_alignment.json", alignment)
                    state["prefix_128_rate"] = alignment["prefix_128_rate"]
                    if alignment["prefix_128_rate"] < 0.95:
                        raise ValueError("greedy 前 128 token 对齐率低于 95%")
                break
            except Exception as error:
                state["failed_pairs"].append(dict(pair=pair.name, error=str(error)))
                write_json(out / "status.json", state)
                if attempt == 2:
                    raise
        state["accepted_pairs"].append(pair.name)
        write_json(out / "status.json", state)
        rebuild(out)
    state["status"] = "complete"


if __name__ == "__main__":
    out = Path(os.environ.get("SDTRY_RESULTS", "/results")) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    state = dict(status="incomplete", accepted_pairs=[], failed_pairs=[])
    try:
        experiment(out, state)
    except BaseException as error:
        state["error"] = str(error)
        raise
    finally:
        write_json(out / "status.json", state)
        print(f"{state['status']}  {out}/status.json")
