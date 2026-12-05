"""Apply an A2D LoRA adapter (peft format, trained with WonjeJeung/A2D) to an already loaded LLaDA model, in memory.

The adapter is merged by hand, W += (alpha / r) * B @ A, so that the same Fast-dLLM LLaDAModelLM class (needed for
the KV caches) runs both the base and the A2D model, and peft does not have to wrap that class.

Checks (any failure raises):
  * adapter_model.safetensors matches --a2d-sha256 when given (the hash is recorded in every run config);
  * every lora_A has its lora_B and both map to an existing Linear weight of the model, with matching shapes;
  * no key other than lora_A / lora_B (modules_to_save or a trained embedding would be silently lost);
  * adapter_config.json has r, lora_alpha and no rank pattern (not supported here) and use_rslora false.
"""
import hashlib
import json
from pathlib import Path

PREFIXES = ("base_model.model.",)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def target_name(key):
    """'base_model.model.model.transformer.blocks.0.q_proj.lora_A.weight' -> ('model.transformer.blocks.0.q_proj.weight', 'A')"""
    for p in PREFIXES:
        if key.startswith(p):
            key = key[len(p):]
    for part, tag in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
        if key.endswith(part):
            return key[: -len(part)] + ".weight", tag
    raise ValueError(f"unexpected adapter key (only lora_A / lora_B are supported): {key}")


def load_adapter(adapter_dir, expected_sha=None):
    from safetensors.torch import load_file
    d = Path(adapter_dir)
    weights = d / "adapter_model.safetensors"
    sha = file_sha256(weights)
    if expected_sha and sha != expected_sha:
        raise ValueError("A2D adapter sha256 mismatch")
    cfg = json.loads((d / "adapter_config.json").read_text())
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("rank/alpha patterns, rsLoRA and DoRA are not supported by this merge")
    return load_file(str(weights)), float(cfg["lora_alpha"]) / int(cfg["r"]), sha


def merge_lora(model, tensors, scale):
    """Merge in place; returns the number of merged weights."""
    import torch
    pairs = {}
    for k, v in tensors.items():
        name, tag = target_name(k)
        pairs.setdefault(name, {})[tag] = v
    params = dict(model.named_parameters())
    for name, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"lora pair incomplete for {name}")
        if name not in params:
            raise ValueError(f"adapter targets a weight the model does not have: {name}")
        w = params[name]
        delta = (ab["B"].to(torch.float32) @ ab["A"].to(torch.float32)) * scale
        if delta.shape != w.shape:
            raise ValueError(f"shape mismatch for {name}: {tuple(delta.shape)} vs {tuple(w.shape)}")
        with torch.no_grad():
            w.copy_((w.to(torch.float32) + delta.to(w.device)).to(w.dtype))
    if not pairs:
        raise ValueError("adapter has no lora weights")
    return len(pairs)


def apply_a2d(model, adapter_dir, expected_sha=None):
    tensors, scale, sha = load_adapter(adapter_dir, expected_sha)
    n = merge_lora(model, tensors, scale)
    return {"a2d_adapter_sha256": sha, "a2d_merged_weights": n, "a2d_scale": scale}
