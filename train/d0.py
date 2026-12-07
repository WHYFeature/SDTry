"""Train only a token-local draft projection against the frozen target distribution."""
from pathlib import Path
import torch
import torch.nn.functional as F


def train_head(model, rows, work, cfg, binding):
    emb = model.get_input_embeddings()
    lm = model.get_output_embeddings()
    head = torch.nn.Linear(emb.embedding_dim, emb.embedding_dim, bias=False, device="cuda")
    with torch.no_grad():
        head.weight.copy_(torch.eye(emb.embedding_dim, device="cuda"))
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["learning_rate"])
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Target must be frozen")
    features = []
    for row in rows:
        ids = torch.tensor([row["ids"]], device="cuda")
        with torch.no_grad():
            out = model(ids, use_cache=False, output_hidden_states=True)
            features.append(dict(ids=ids.cpu(), embedding=emb(ids).cpu(), final=out.hidden_states[-1].cpu()))
    feature_file = work / "features.pt"
    torch.save(features, feature_file)
    features = torch.load(feature_file, weights_only=True)
    for f in features:
        x = f["embedding"].cuda()
        with torch.no_grad():
            teacher = lm(f["final"].cuda()).float().softmax(-1)
        logits = lm(head(x.float()).to(lm.weight.dtype)).float()
        loss = F.kl_div(logits.log_softmax(-1), teacher, reduction="sum") / x.shape[1]
        (loss / len(features)).backward()
    norm = head.weight.grad.norm().item()
    if not (0 < norm < float("inf") and torch.isfinite(loss)):
        raise RuntimeError("D0 numerical gate failed")
    optimizer.step()
    checkpoint = work / "head.pt"
    torch.save(dict(binding=binding, state=head.state_dict()), checkpoint)
    restored = torch.load(checkpoint, weights_only=True)
    if restored["binding"] != binding:
        raise ValueError("Draft binding mismatch")
    reloaded = torch.nn.Linear(emb.embedding_dim, emb.embedding_dim, bias=False, device="cuda")
    reloaded.load_state_dict(restored["state"])
    ntokens = sum(f["ids"].numel() for f in features)
    return reloaded.eval(), dict(last_sample_kl=loss.item(), grad_norm=norm, tokens=ntokens,
                                 bytes_per_token=feature_file.stat().st_size / ntokens,
                                 feature_shapes=[list(f["final"].shape) for f in features],
                                 feature_dtype=str(features[0]["final"].dtype),
                                 layers=["input_embedding", "final_norm"], position="chat template tokens, same position")
