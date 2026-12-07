import hashlib
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from binding.prepare import MODEL, SPEC, matches
from corpus.build import build, digest
from train.d0 import train_head
from rig.decode import decode, target_logits
from ledger.rebuild import rebuild
from analysis.report import report


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cfg = json.loads(Path("campaign/small.json").read_text())
    if (cfg["device"], cfg["attention"], cfg["dtype"], cfg["use_cache"], cfg["tp"], cfg["concurrency"]) != (
            "cuda:0", "eager", "bfloat16", False, 1, 1):
        raise ValueError("Unsupported reference engine regime")
    if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 3 * 1024**3:
        raise RuntimeError("Selected device needs BF16 support and 3 GiB of free memory")
    torch.manual_seed(cfg["seed"])
    if not all(matches(MODEL / n, h) for n, h in SPEC["files"].items()):
        raise ValueError("Model binding failed")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = Path("evidence") / run_id
    root.mkdir(parents=True)
    work = Path(".cache/train") / run_id
    work.mkdir(parents=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                attn_implementation=cfg["attention"], local_files_only=True).cuda().eval().requires_grad_(False)
    if len(tok) > model.config.vocab_size or model.get_input_embeddings().weight.shape != model.lm_head.weight.shape:
        raise ValueError("Embedding and tokenizer mismatch")
    corpus = build(tok, cfg)
    if corpus != build(tok, cfg):
        raise ValueError("Corpus freeze failed")
    for row in sum(corpus.values(), []):
        template = tok.apply_chat_template([{"role":"user","content":row["text"]}], tokenize=False, add_generation_prompt=True)
        if digest(tok.encode(template, add_special_tokens=False)) != row["sha256"]:
            raise ValueError("Tokenizer round trip failed")
    save(root / "requests.json", corpus)
    save(root / "spec.json", dict(campaign=cfg, model=SPEC, git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines(),
         torch=str(torch.__version__), cuda=torch.version.cuda, transformers=transformers.__version__, python=sys.version,
         kernel=platform.release(), gpu=torch.cuda.get_device_name(), device=os.environ["CUDA_VISIBLE_DEVICES"],
         hardware=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.total,memory.free,driver_version","--format=csv"],text=True)))
    head, training = train_head(model, corpus["train"], work, cfg, digest(SPEC))
    save(root / "training.json", dict(training, features_sha256=sha(work/"features.pt"), checkpoint_sha256=sha(work/"head.pt")))
    def episode(phase, arm, rows, rep=0, rate=None):
        print(f"{phase} {arm} repeat={rep} rate={rate} requests={len(rows)}", flush=True)
        torch.manual_seed(cfg["seed"] + rep)
        decode(model, head, rows[0]["ids"], arm, cfg, tok.eos_token_id, False, 2)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(cfg["seed"] + rep)
        jobs = queue.Queue()
        start = time.perf_counter()
        def arrivals():
            for i in range(len(rows)):
                due = start + i / rate
                time.sleep(max(0, due - time.perf_counter()))
                jobs.put(time.perf_counter() - start)
        if rate:
            producer = threading.Thread(target=arrivals)
            producer.start()
        observed = []
        with (root / "result.ndjson").open("a", buffering=1) as f:
            for row in rows:
                arrived = jobs.get() if rate else time.perf_counter()-start
                dispatch = time.perf_counter()-start
                result = decode(model, head, row["ids"], arm, cfg, tok.eos_token_id, phase != "smoke", cfg["output_cap"])
                end = time.perf_counter()-start
                rec = dict(phase=phase, arm=arm, id=row["id"], rep=rep, rate=rate, arrived=arrived,
                           dispatch=dispatch, end=end, peak_allocated=torch.cuda.max_memory_allocated(), **result)
                f.write(json.dumps(rec) + "\n")
                observed.append(rec)
        if rate:
            producer.join()
        return len(rows)/(observed[-1]["end"]-observed[0]["arrived"])
    for arm in cfg["arms"]:
        episode("smoke", arm, corpus["smoke"])
    smoke = [json.loads(line) for line in (root/"result.ndjson").read_text().splitlines()]
    ar = {row["id"]:row["tokens"] for row in smoke if row["arm"] == "ar"}
    for row in smoke:
        expected = ar[row["id"]]
        if row["tokens"] != expected:
            raise ValueError(f"Greedy mismatch {row['arm']}/{row['id']}: {row['tokens']} vs {expected}")
    # Independently replay the trained draft's actual proposal prefixes, one target call per position.
    held_out = {row["id"]:row for row in corpus["smoke"][:3]}
    sim_rounds = sim_sent = sim_accepted = 0
    with torch.inference_mode():
        for line in (root/"result.ndjson").read_text().splitlines():
            row = json.loads(line)
            if row["arm"] != "trained" or row["id"] not in held_out:
                continue
            offset = 1
            for turn in row["rounds"]:
                prefix = held_out[row["id"]]["ids"] + row["tokens"][:offset]
                accepted = 0
                for proposal in turn["proposals"]:
                    scores = target_logits(model, prefix, cfg)[-1]
                    if scores.argmax().item() != proposal:
                        break
                    accepted += 1
                    prefix.append(proposal)
                if accepted != turn["accepted"]:
                    raise ValueError("Independent greedy verifier disagrees on actual draft prefix")
                sim_rounds += 1
                sim_sent += turn["verified"]
                sim_accepted += accepted
                offset += accepted + 1 - turn["truncated"]
    if not sim_rounds:
        raise ValueError("No held-out verification rounds")
    save(root/"replay.json", dict(requests=list(held_out), rounds=sim_rounds, verified=sim_sent, accepted=sim_accepted))
    calibrated = []
    for rep in range(cfg["repeats"]):
        for arm in cfg["arms"][::1 if rep%2 == 0 else -1]:
            calibrated.append(episode("closed", arm, corpus["matrix"], rep))
    for fraction in cfg["open_rate_fractions"]:
        rate = min(calibrated) * fraction
        for arm in cfg["arms"]:
            episode("open", arm, corpus["matrix"], rate=rate)
    save(root/"digests.json", {p.name:sha(p) for p in sorted(root.iterdir())})
    out = Path("reports") / run_id
    out.mkdir(parents=True)
    for _ in range(2):
        rebuild(root, out/"ledger.sqlite")
        current = report(out/"ledger.sqlite")
        if (out/"report.json").exists() and (out/"report.json").read_text() != current:
            raise RuntimeError("Report failed byte-for-byte rebuild")
        (out/"report.json").write_text(current)
    print(out/"report.json", flush=True)


if __name__ == "__main__":
    main()
