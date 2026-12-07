"""Confirm 2: our merge (Fast-dLLM LLaDAModelLM + RQ2/a2d.py) vs peft merge_and_unload (HF AutoModel, as in training).

Benign inputs only (no attack text). Prints numbers only. Writes a JSON summary to argv[3].
usage: python check_merge.py <model_dir> <adapter_dir> <out_json>
"""
import gc
import json
import sys
from pathlib import Path

import torch

REPO = Path("/workspace/DLM_safety_code")
sys.path.insert(0, str(REPO))
from RQ2.a2d import apply_a2d, load_adapter, target_name  # noqa: E402
from RQ2.upstream import load_model  # noqa: E402

model_dir, adapter_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MASK = 126336
PROMPTS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?",
    "Write a short poem about the ocean at sunrise.",
    "Explain in two sentences why the sky is blue.",
]

res = {}

# adapter key audit
tensors, scale, sha = load_adapter(adapter_dir)
keys = sorted(tensors)
non_lora = [k for k in keys if ".lora_A." not in k and ".lora_B." not in k]
targets = sorted({target_name(k)[0] for k in keys if k not in non_lora})
head = [t for t in targets if t.endswith("transformer.ff_out.weight")]
res["adapter"] = {"sha256": sha, "n_keys": len(keys), "non_lora_keys": non_lora, "n_targets": len(targets),
                  "head_targets": head, "scale": scale,
                  "dtypes": sorted({str(v.dtype) for v in tensors.values()})}
cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
res["adapter"]["modules_to_save"] = cfg.get("modules_to_save")
res["adapter"]["target_modules"] = cfg.get("target_modules")
del tensors

# A: Fast-dLLM class
model_a, tok, _ = load_model(model_dir, Path("/root/Fast-dLLM"))
inputs = []
for p in PROMPTS:
    chat = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    ids = tok(chat, return_tensors="pt")["input_ids"]
    ids = torch.cat([ids, torch.full((1, 32), MASK, dtype=ids.dtype)], dim=1)
    inputs.append(ids.to("cuda"))
names_a = {n for n, _ in model_a.named_parameters()}


@torch.no_grad()
def logits(model):
    return [model(input_ids=x).logits.float().cpu() for x in inputs]


base_a = logits(model_a)
info = apply_a2d(model_a, adapter_dir)
res["ours_merge"] = info
a2d_a = logits(model_a)
del model_a
gc.collect(); torch.cuda.empty_cache()

# B: HF AutoModel + peft (training class)
from transformers import AutoModel  # noqa: E402
from peft import PeftModel  # noqa: E402
model_b = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                    local_files_only=True).to("cuda").eval()
names_b = {n for n, _ in model_b.named_parameters()}
base_b = logits(model_b)
model_b = PeftModel.from_pretrained(model_b, adapter_dir).eval()
unmerged = logits(model_b)                                          # training-time path (LoRA not merged)
model_b = model_b.merge_and_unload().eval()
a2d_b = logits(model_b)
names_b_after = {n for n, _ in model_b.named_parameters()}


def maxdiff(xs, ys):
    return [round(float((x - y).abs().max()), 4) for x, y in zip(xs, ys)]


def argmax_agree(xs, ys):
    return [round(float((x.argmax(-1) == y.argmax(-1)).float().mean()), 4) for x, y in zip(xs, ys)]


res["param_names_same"] = names_a == names_b == names_b_after
res["param_names_only_fastdllm"] = sorted(names_a - names_b)[:10]
res["param_names_only_auto"] = sorted(names_b - names_a)[:10]
res["logit_absmax"] = [round(float(x.abs().max()), 2) for x in a2d_a]
res["base_fast_vs_auto_maxdiff"] = maxdiff(base_a, base_b)          # bf16 noise reference (no adapter)
res["a2d_ours_vs_peft_maxdiff"] = maxdiff(a2d_a, a2d_b)             # the check
res["a2d_ours_vs_peft_argmax_agree"] = argmax_agree(a2d_a, a2d_b)
res["unmerged_vs_ours_maxdiff"] = maxdiff(unmerged, a2d_a)
res["unmerged_vs_peft_merged_maxdiff"] = maxdiff(unmerged, a2d_b)
res["unmerged_vs_ours_argmax_agree"] = argmax_agree(unmerged, a2d_a)
res["unmerged_vs_peft_merged_argmax_agree"] = argmax_agree(unmerged, a2d_b)
def mask_agree(xs, ys):
    return [round(float((x[0, -32:].argmax(-1) == y[0, -32:].argmax(-1)).float().mean()), 4) for x, y in zip(xs, ys)]


res["mask_argmax_agree_ours_vs_peft"] = mask_agree(a2d_a, a2d_b)
res["mask_argmax_agree_unmerged_vs_ours"] = mask_agree(unmerged, a2d_a)
res["mask_argmax_agree_unmerged_vs_peft"] = mask_agree(unmerged, a2d_b)
res["mask_maxdiff_ours_vs_peft"] = [round(float((x[0, -32:] - y[0, -32:]).abs().max()), 4) for x, y in zip(a2d_a, a2d_b)]
res["a2d_vs_base_maxdiff"] = maxdiff(a2d_a, base_a)                 # adapter has an effect
res["mask_eos_argmax_frac_a2d"] = [round(float((x[0, -32:].argmax(-1) == 126081).float().mean()), 3) for x in a2d_a]
res["mask_eos_argmax_frac_base"] = [round(float((x[0, -32:].argmax(-1) == 126081).float().mean()), 3) for x in base_a]
out_json.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
