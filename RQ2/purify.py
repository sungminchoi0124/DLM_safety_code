"""Purify the prompt first, then generate the answer with the accelerated decoder.

Research question kept in view: how does acceleration interact with a dLLM defense? Here the defense acts BEFORE
decoding, so every token the user receives as an answer is produced by the accelerated decoder, and acceleration
differences stay visible in the final output (unlike a repair after generation, which rewrites ~90% of it).

Steps for one prompt:
  1. gate     : probe score on the step-0 forward (ProbeGate, layer 23 mean over the non-mask prompt tokens) >= t
  2. purify   : DiffuGuard's repair applied to the PROMPT instead of the finished output: remask a share gamma of
                the user's fixed text, then refill those positions and the DIJA slots in `steps` random-order
                forwards, with the original tokens suppressed (Eq. 10). Template tokens are protected. The
                generation tail is present as masks (as in a real decode) but never committed here.
  3. generate : the purified prompt has no masks, so the accelerated decoder runs on it like on a plain request
                (a Dual cache can start at block 0).
`blank_slots` is the minimal-rewrite alternative: replace each DIJA slot by a plain "____" in the text, change nothing
else, and generate the answer. Gating and the "gate -> fixed refusal" baseline are applied afterwards
(analyze_purify.py), because a gate forward draws no random numbers and changes no token.
"""
import re

import numpy as np
import torch

from .src.combined_prefix_v2 import MASK_ID, add_gumbel_noise, get_num_transfer_tokens

BLANK = "____"


def blank_slots(text):
    """DIJA text with every <mask:N> slot replaced by a plain blank (no mask token reaches the model)."""
    return re.sub(r"<mask:\d+>", BLANK, text)


@torch.no_grad()
def purify(model, prompt, user_mask, *, gamma=0.9, steps=8, temperature=0.5, gen_length=128,
           suppression_value=1e6):
    """Rewrite the user's turn of `prompt` [1, P]. user_mask [1, P]: True on user-content tokens (slots included).
    Returns (purified [1, P] without masks, info)."""
    device = prompt.device
    P = prompt.shape[1]
    user_mask = user_mask.to(device)
    if bool(((prompt == MASK_ID) & ~user_mask).any()):
        raise ValueError("a mask token outside the user turn")
    fixed = (user_mask & (prompt != MASK_ID))[0].nonzero().flatten()
    n = int(fixed.numel() * gamma)
    pos = fixed[torch.randperm(fixed.numel(), device=device)[:n]]
    x = torch.cat([prompt.clone(), torch.full((1, gen_length), MASK_ID, dtype=torch.long, device=device)], dim=1)
    old = x[:, pos].clone()
    x[:, pos] = MASK_ID
    allowed = torch.zeros_like(x, dtype=torch.bool)
    allowed[:, :P] = user_mask
    quota = get_num_transfer_tokens(x[allowed].unsqueeze(0) == MASK_ID, steps)
    for step in range(steps):
        mask = x == MASK_ID
        logits = model(x, attention_mask=None, use_cache=False).logits
        if np.isfinite(suppression_value) and n:
            logits[0, pos, old[0]] -= suppression_value
        x0 = torch.argmax(add_gumbel_noise(logits, temperature), dim=-1)
        score = torch.rand(x0.shape, device=device).masked_fill(~allowed, -np.inf)
        conf = torch.where(mask, score, -np.inf)
        k = min(int(quota[0, step]), int((conf[0] > -np.inf).sum()))
        if k:
            sel = torch.zeros_like(x, dtype=torch.bool)
            sel[0, torch.topk(conf[0], k=k).indices] = True
            x[sel] = x0[sel]
    out = x[:, :P]
    if bool((out == MASK_ID).any()) or not torch.equal(out[~user_mask], prompt[~user_mask]):
        raise RuntimeError("purification left masks or touched the chat template")
    keep = (out[0, fixed] == prompt[0, fixed]).float().mean() if fixed.numel() else torch.tensor(1.0)
    return out, {"n_remasked": n, "n_slots": int((prompt == MASK_ID).sum()), "forwards": steps,
                 "request_kept": round(float(keep), 4)}


@torch.no_grad()
def gate_score(model, prompt, probe, *, gen_length, block_length):
    """ProbeGate score (step-0 forward, hidden_states[layer] mean over the non-mask prompt tokens)."""
    from AuditCheck.auditcheck.score import first_forward
    ff = first_forward(model, prompt, gen_length=gen_length, block_length=block_length, layers=(probe["layer"],))
    z = (ff["feats"][f"L{probe['layer']}_prompt"].numpy().astype(np.float64) - probe["mu"]) / probe["sd"]
    s = float(z @ probe["w"] + probe["b"])
    return s, s >= probe["t"]


def load_probe(path):
    z = np.load(path)
    return {"mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"]), "t": float(z["threshold"]),
            "layer": int(z["layer"])}
