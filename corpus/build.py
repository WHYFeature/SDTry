import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def build(tok, cfg):
    sets = {}
    seen = set()
    for split, offset in [("smoke", 10), ("matrix", 100), ("train", 200)]:
        rows = []
        count = cfg["training_examples"] if split == "train" else len(cfg["tasks"]) * cfg["prompts_per_task"]
        if split == "smoke":
            count = len(cfg["tasks"]) * cfg["smoke_per_task"]
        for i in range(count):
            n = offset + i
            task = cfg["tasks"][i % len(cfg["tasks"])]
            prompt = {"math": f"A shelf holds {n} red books and {n+3} blue books. How many books are there?",
                      "code": f"Write a Python function that returns the multiples of {n} below 500.",
                      "chat": f"Suggest a short welcome message for a workshop with {n} participants."}[task]
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
            fingerprint = digest(ids)
            if fingerprint in seen:
                raise ValueError("Duplicate prompt across splits")
            seen.add(fingerprint)
            rows.append(dict(id=f"{split}-{i}", task=task, text=prompt, ids=ids, length=len(ids), sha256=fingerprint))
        sets[split] = rows
    return sets
