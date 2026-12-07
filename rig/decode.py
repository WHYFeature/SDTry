import time
import torch


def distribution(logits, cfg):
    p = (logits.float() / cfg["temperature"]).softmax(-1)
    ranked, idx = p.sort(descending=True)
    ranked[ranked.cumsum(-1) - ranked >= cfg["top_p"]] = 0
    return torch.zeros_like(p).scatter_(0, idx, ranked / ranked.sum())


def pick(logits, sample, cfg):
    if sample:
        return distribution(logits, cfg).multinomial(1).item()
    return logits.argmax().item()


def lookup(prefix):
    last = prefix[-1]
    for i in range(len(prefix) - 2, -1, -1):
        if prefix[i] == last:
            return prefix[i + 1]
    return last


def target_logits(model, sequence, cfg):
    # Right-side positions are unreachable from the real prefix under causal attention.
    # Keep identical GEMM shapes for single-token and block verification on BF16 CUDA.
    width = cfg["forward_width"]
    if len(sequence) > width:
        raise ValueError(f"Prefix length {len(sequence)} exceeds the fixed forward width {width}")
    padded = sequence + [0] * (width - len(sequence))
    x = torch.tensor([padded], device="cuda")
    return model(x, use_cache=False).logits[0, :len(sequence)]


@torch.inference_mode()
def decode(model, head, ids, arm, cfg, eos, sample, cap):
    start = time.perf_counter()
    prefix = list(ids)
    tokens, times, rounds = [], [], []

    def forward(sequence):
        return target_logits(model, sequence, cfg)

    def emit(token):
        tokens.append(token)
        prefix.append(token)
        times.append(time.perf_counter() - start)
        return len(tokens) == cap or (not sample and token == eos)

    stopped = emit(pick(forward(prefix)[-1], sample, cfg))
    while not stopped:
        if arm == "ar":
            stopped = emit(pick(forward(prefix)[-1], sample, cfg))
            continue
        draft_start = time.perf_counter()
        scratch = prefix.copy()
        for _ in range(cfg["block"]):
            if arm == "lookup":
                token = lookup(scratch)
            else:
                last = torch.tensor([scratch[-1]], device="cuda")
                x = model.get_input_embeddings()(last)
                token = model.get_output_embeddings()(head(x.float()).to(x.dtype)).argmax().item()
            scratch.append(token)
        verify_start = time.perf_counter()
        proposals = scratch[len(prefix):]
        logits = forward(scratch)[len(prefix)-1:]
        accepted = 0
        for i, token in enumerate(proposals):
            if sample:
                p = distribution(logits[i], cfg)
                # The two drafters propose a point mass. On rejection remove its support.
                if torch.rand((), device="cuda").item() >= p[token].item():
                    p[token] = 0
                    correction = p.multinomial(1).item()
                    break
            elif (correction := logits[i].argmax().item()) != token:
                break
            accepted += 1
        else:
            correction = pick(logits[-1], sample, cfg)
        block = proposals[:accepted] + [correction]
        emitted = 0
        for token in block:
            emitted += 1
            stopped = emit(token)
            if stopped:
                break
        rounds.append(dict(proposals=proposals, verified=len(proposals), accepted=accepted, truncated=len(block)-emitted,
                           draft_s=verify_start-draft_start, verify_s=time.perf_counter()-verify_start))
    return dict(tokens=tokens, arrival_s=times, elapsed_s=time.perf_counter()-start,
                rounds=None if arm == "ar" else rounds)
