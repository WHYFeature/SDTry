"""Freeze Qwen chat requests from the pinned SD worktree, using the official template."""
import hashlib
import json
import os
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from settings import ROOT


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def shorten(text, length, encode):
    # Preserve the instruction; trim only the reference excerpt.
    excerpt, separator, question = text.rpartition("\n\n问题：")
    if not separator:
        raise ValueError("missing math question delimiter")
    def messages(end):
        return [{"role": "user", "content": excerpt[:end] + separator + question}]
    low, high = 0, len(excerpt)
    while high - low > 1:
        mid = (low + high) // 2
        if len(encode(messages(mid))) <= length:
            low = mid
        else:
            high = mid
    for end in range(max(1, low - 24), min(len(excerpt), low + 24) + 1):
        if len(encode(messages(end))) == length:
            return messages(end)
    # A BPE merge can skip the desired length at the excerpt boundary.
    # Use a short dotted separator and verify the complete templated input.
    for end in range(low, max(0, low - 24), -1):
        for dots in range(1, 12):
            candidate = [{"role": "user", "content": excerpt[:end] + " ." * dots + separator + question}]
            if len(encode(candidate)) == length:
                return candidate
    raise ValueError(f"could not fit {length} tokens")


def generated_inputs():
    """Public arithmetic exercises with no dependency on a corpus or private data."""
    smoke, references = [], []
    for i in range(1, 21):
        for task, prompt in (
            ("math", f"求从 {i} 到 {i + 12} 的所有整数之和，给出计算式。"),
            ("code", f"写一个 Python 函数返回列表中所有能被 {i + 1} 整除的整数，给一个示例。"),
            ("dialogue", f"我有 {i + 10} 分钟整理书架。请给我两步建议。"),
        ):
            smoke.append(dict(id=f"generated-{task}-{i:02}", task=task,
                              messages=[{"role": "user", "content": prompt}]))
    for i in range(1, 9):
        # Include the facts needed to answer before the trimmable reference material.
        header = f"仓库起始库存 {20 * i} 件，每天入库 {i + 3} 件、出库 {i} 件。以下为历史盘点记录。\n"
        ledger = "\n".join(f"记录 {n}：库位 {n % 31}，盘点数量 {(n * 17 + i) % 83} 件。" for n in range(1, 400))
        question = "\n\n问题：按给定出入库规则，计算十天后的库存，解释计算方法并验证结果。"
        references.append(dict(id=f"generated-ledger-{i:02}", task="math", license="CC0-1.0",
                               messages=[{"role": "user", "content": header + ledger + question}]))
    return smoke, references


def freeze(source, tokenizer_dir, destination):
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    template_text = json.loads((tokenizer_dir / "tokenizer_config.json").read_bytes())["chat_template"]
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template_text)

    def encode(messages):
        text = template.render(messages=messages, enable_thinking=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False).ids

    def read(name):
        return [json.loads(line) for line in (source / name).read_bytes().splitlines()]

    if source is None:
        smoke, originals = generated_inputs()
    else:
        smoke = read("smoke.jsonl")
        originals = [r for r in read("performance.jsonl") if r["task"] == "math" and r["target_tokens"] == 8192]
    if any(sum(row["task"] == task for row in smoke) != 20 for task in ("math", "code", "dialogue")) or len(smoke) != 60:
        raise ValueError("expected 60 frozen smoke samples")
    if len(originals) != 8:
        raise ValueError("expected eight math references")
    performance, cells = [], []
    for length, limit, concurrency in [(1024, 256, 1), (2048, 1024, 8)]:
        sample_ids = []
        for index, row in enumerate(originals, 1):
            sample_id = f"math-{length}-{index:03}"
            messages = shorten(row["messages"][0]["content"], length, encode)
            performance.append(dict(id=sample_id, messages=messages, task="math", license=row["license"],
                                    source=row["id"], target_tokens=length, output_limits=[limit]))
            sample_ids.append(sample_id)
        cells.append(dict(cell_id=f"math-{length}-{limit}-c{concurrency}", task="math", input_tokens=length,
                          max_tokens=limit, concurrency=concurrency, sample_ids=sample_ids))
    lengths = ["| ID | Qwen input tokens |", "|---|---:|"]
    for row in smoke + performance:
        ids = encode(row["messages"])
        row.update(input_tokens=len(ids), prompt_ids_sha256=hashlib.sha256(canonical(ids)).hexdigest())
        lengths.append(f"| {row['id']} | {len(ids)} |")
    destination.mkdir(parents=True, exist_ok=True)
    contents = {"cells.json": canonical(cells) + b"\n", "lengths.md": ("\n".join(lengths)+"\n").encode()}
    for name, rows in [("smoke", smoke), ("performance", performance)]:
        contents[name + ".jsonl"] = b"".join(canonical(r) + b"\n" for r in rows)
    entries = []
    for name, data in sorted(contents.items()):
        (destination / name).write_bytes(data)
        entries.append(hashlib.sha256(data).hexdigest() + "  " + name)
    return ("\n".join(entries) + "\n").encode()


def prepare_models():
    from huggingface_hub import snapshot_download
    from settings import TARGET, TARGET_SHA, DRAFT, DRAFT_SHA
    paths = []
    for repo, sha in [(TARGET, TARGET_SHA), (DRAFT, DRAFT_SHA)]:
        # A snapshot directory exists as soon as the first file arrives.
        # Check the complete fixed inventory before allowing an offline hit.
        from huggingface_hub.constants import HF_HUB_CACHE
        cached = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / sha
        required = {"config.json", "model.safetensors"}
        if repo == TARGET:
            index = cached / "model.safetensors.index.json"
            required = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                        "merges.txt", "vocab.json", index.name}
            if index.is_file():
                required.update(json.loads(index.read_bytes())["weight_map"].values())
        if all((cached / name).is_file() for name in required):
            paths.append(cached)
            continue
        paths.append(Path(snapshot_download(repo, revision=sha, allow_patterns=[
            "*.safetensors", "*.json", "*.jinja", "merges.txt", "vocab.txt", "*.model"
        ])))
    generated = os.environ.get("SDTRY_WORKLOAD") == "generated"
    source = None if generated else Path(os.environ.get("SDTRY_SOURCE", "/source"))
    frozen = freeze(source, paths[0], ROOT / "requests")
    lock = "generated.sha256" if generated else "manifest.sha256"
    if frozen != (ROOT / "requests" / lock).read_bytes():
        raise RuntimeError("生成的请求与已提交的冻结哈希不一致")
    return paths
