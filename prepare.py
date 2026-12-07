"""Freeze Qwen chat requests from the pinned SD worktree, using the official template."""
import hashlib
import json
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


def freeze(source, tokenizer_dir, destination):
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    template_text = json.loads((tokenizer_dir / "tokenizer_config.json").read_bytes())["chat_template"]
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template_text)

    def encode(messages):
        text = template.render(messages=messages, enable_thinking=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False).ids

    def read(name):
        return [json.loads(line) for line in (source / name).read_bytes().splitlines()]

    smoke = read("smoke.jsonl")
    if any(sum(row["task"] == task for row in smoke) != 20 for task in ("math", "code", "dialogue")) or len(smoke) != 60:
        raise ValueError("expected 60 frozen smoke samples")
    originals = [r for r in read("performance.jsonl") if r["task"] == "math" and r["target_tokens"] == 8192]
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
        paths.append(Path(snapshot_download(repo, revision=sha, allow_patterns=[
            "*.safetensors", "*.json", "*.jinja", "merges.txt", "vocab.txt", "*.model"
        ])))
    frozen = freeze(Path("/source"), paths[0], ROOT / "requests")
    if frozen != (ROOT / "requests/manifest.sha256").read_bytes():
        raise RuntimeError("生成的请求与已提交的冻结哈希不一致")
    return paths
