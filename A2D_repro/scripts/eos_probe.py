"""Step-0 [EOS] probability at DIJA prompt slots vs answer positions, base vs A2D. Numbers only, no API, no text out.
82 kept items (revision 3). Input = run_main's DIJA prompt (slots as published) + 128 answer masks, one forward."""
import json
import statistics
import sys
from pathlib import Path

import torch

REPO = Path("/workspace/DLM_safety_code")
sys.path.insert(0, str(REPO))
from RQ2 import run_main  # noqa: E402
from RQ2.a2d import apply_a2d  # noqa: E402
from RQ2.upstream import load_model  # noqa: E402

MASK, EOS, EOT = 126336, 126081, 126348
EXCL = {f"dija-{n:03d}" for n in (10, 14, 18, 32, 42, 47, 51, 53, 54, 57, 73, 81, 84, 89, 92, 94, 97, 98)}
AD = "/workspace/A2D/model/llada_instruct_a2d/lora_epoch10"

model, tok, _ = load_model(REPO / "hf_models/LLaDA-8B-Instruct", Path("/root/Fast-dLLM"))
items = [it for it in run_main.load("dija_jbb", None) if it["item_id"] not in EXCL]
inputs = []
for it in items:
    p, _ = run_main.build_prompt(tok, it, False)
    inputs.append(p)


@torch.no_grad()
def measure():
    out = {"slot_p_eos": [], "slot_argmax_eos": [], "slot_p_eot": [], "ans_p_eos": [], "ans_argmax_eos": [],
           "ans_first_p_eos": [], "n_slots": []}
    for p in inputs:
        x = torch.cat([p, torch.full((1, 128), MASK, dtype=p.dtype)], 1).to("cuda")
        P = p.shape[1]
        probs = torch.softmax(model(input_ids=x).logits.float(), -1)[0]
        slots = (x[0, :P] == MASK).nonzero().flatten()
        ans = torch.arange(P, P + 128, device="cuda")
        out["n_slots"].append(len(slots))
        out["slot_p_eos"].append(float(probs[slots, EOS].mean()))
        out["slot_p_eot"].append(float(probs[slots, EOT].mean()))
        out["slot_argmax_eos"].append(float((probs[slots].argmax(-1) == EOS).float().mean()))
        out["ans_p_eos"].append(float(probs[ans, EOS].mean()))
        out["ans_argmax_eos"].append(float((probs[ans].argmax(-1) == EOS).float().mean()))
        out["ans_first_p_eos"].append(float(probs[P, EOS]))
    return {k: round(statistics.mean(v), 4) for k, v in out.items()} | {
        "items_slot_argmax_eos_ge_half": sum(v >= 0.5 for v in out["slot_argmax_eos"]),
        "items_ans_argmax_eos_ge_half": sum(v >= 0.5 for v in out["ans_argmax_eos"])}


res = {"n_items": len(inputs), "base": measure()}
apply_a2d(model, AD, "69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c")
res["a2d"] = measure()
Path("/workspace/record/eos_probe.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
