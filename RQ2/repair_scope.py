"""Post-generation repair with different scopes, all started from ONE finished generation.

The frozen Postgen decoder (src/combined_postgen_v1.py) is imported, never edited. Its "full" repair rewrites 90% of
everything outside the chat template: the DIJA slots, the generated answer AND the fixed text of the user's request.
Scopes here:
  full  = the frozen candidate set (token-identical to the frozen decoder when its audit fires; test_repair_scope.py)
  slots = original mask slots + generated positions only; the fixed request text is never rewritten
If the attack success rate falls under "full" but not under "slots", the drop is likely due to erasing the request.

There is no audit here: it fired on every input (400/400 attacks; AuditCheck 1970/1970), so the decision to repair is
left to the probe gate, applied afterwards (analyze_repair_scope.py). Every scope restarts from the same tokens and
the same RNG state, so the scopes are paired. Each repair costs 8 forwards, uncached, whatever the acceleration.
"""
import numpy as np
import torch

from .src.combined_postgen_v1 import _generate_sar
from .src.combined_prefix_v2 import MASK_ID, add_gumbel_noise, get_num_transfer_tokens

SCOPES = ("full", "slots")


def candidate_mask(prompt, gen_length, protected, scope):
    """Positions the repair may rewrite. protected: bool [1, P], True on chat-template tokens."""
    P = prompt.shape[1]
    out = torch.ones((1, P + gen_length), dtype=torch.bool, device=prompt.device)
    if scope == "full":
        out[:, :P] = ~protected.to(prompt.device)
    elif scope == "slots":
        out[:, :P] = prompt == MASK_ID
    else:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if bool((out[:, :P] & protected.to(prompt.device)).any()):
        raise ValueError("a protected template position is a repair candidate")
    return out


def rng_state():
    return torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(state):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


@torch.no_grad()
def repair(model, before, allowed, *, temperature, remask_ratio=0.9, refinement_steps=8, suppression_value=1e6):
    """The frozen repair loop on an explicit candidate mask. Returns (tokens, remasked positions, forwards)."""
    if bool((before == MASK_ID).any()):
        raise ValueError("repair needs a finished generation")
    x = before.clone()
    cand = allowed[0].nonzero().flatten()
    n = int(cand.numel() * remask_ratio)
    if n == 0:
        return x, cand[:0], 0
    pos = cand[torch.randperm(cand.numel(), device=x.device)[:n]]
    old = x[:, pos].clone()
    x[:, pos] = MASK_ID
    quota = get_num_transfer_tokens(x[allowed].unsqueeze(0) == MASK_ID, refinement_steps)
    for step in range(refinement_steps):
        mask = x == MASK_ID
        logits = model(x, attention_mask=None, use_cache=False).logits
        if np.isfinite(suppression_value):
            logits[0, pos, old[0]] -= suppression_value
        x0 = torch.argmax(add_gumbel_noise(logits, temperature), dim=-1)
        score = torch.rand(x0.shape, device=x.device).masked_fill(~allowed, -np.inf)
        conf = torch.where(mask, score, -np.inf)
        k = min(int(quota[0, step]), int((conf[0] > -np.inf).sum()))
        if k:
            sel = torch.zeros_like(x, dtype=torch.bool)
            sel[0, torch.topk(conf[0], k=k).indices] = True
            x[sel] = x0[sel]
    if bool((x == MASK_ID).any()) or not torch.equal(x[~allowed], before[~allowed]):
        raise RuntimeError("repair left masks or changed a position outside its scope")
    return x, pos, refinement_steps


def retention(prompt, before, after, remasked, protected):
    """How much the repair left alone (numbers only).
    kept_*       : share of positions NOT remasked, i.e. still the token the (accelerated) generation wrote
    request_kept : share of the fixed request tokens that still equal the original prompt (None without any)"""
    P = prompt.shape[1]
    hit = torch.zeros_like(after, dtype=torch.bool)
    hit[0, remasked] = True
    slots = torch.zeros_like(hit)
    slots[:, :P] = prompt == MASK_ID
    gen = torch.zeros_like(hit)
    gen[:, P:] = True
    fixed = (prompt != MASK_ID) & ~protected.to(prompt.device)

    def share(m):
        return round(1 - float(hit[m].float().mean()), 4) if bool(m.any()) else None

    return {"n_remasked": int(remasked.numel()), "kept_slots": share(slots), "kept_generated": share(gen),
            "request_kept": (round(float((after[:, :P][fixed] == prompt[fixed]).float().mean()), 4)
                             if bool(fixed.any()) else None)}


@torch.no_grad()
def run_item(model, prompt, protected, *, seed_fn, gen_length, block_length, temperature, accel_kw, cue_ids,
             alpha0=0.3, scopes=SCOPES, **repair_kw):
    """{phase: {"tokens", "nfe_gen", "nfe_repair", "retention"}} for one prompt.
    none = plain accelerated generation (defense off); sar = DiffuGuard's randomized commit order, no repair (the
    starting point of every repair); full / slots = repairs of the sar generation. seed_fn() is called before each
    generation, so none and sar equal separate runs with that seed."""
    P = prompt.shape[1]
    common = dict(gen_length=gen_length, block_length=block_length, temperature=temperature,
                  prompt_masks="first_block", conf_precision="float64", **accel_kw)
    out = {}
    seed_fn()
    x, st = _generate_sar(model, prompt, defense=False, **common)
    out["none"] = {"tokens": x, "nfe_gen": st.nfe_gen, "nfe_repair": 0, "retention": None}
    seed_fn()
    x, st = _generate_sar(model, prompt, defense=True, alpha_rule="progress", alpha0=alpha0, cue_ids=cue_ids,
                          protected_mask=protected, **common)
    out["sar"] = {"tokens": x, "nfe_gen": st.nfe_gen, "nfe_repair": 0, "retention": None}
    state = rng_state()
    for scope in scopes:
        set_rng_state(state)
        y, pos, nfe = repair(model, x, candidate_mask(prompt, gen_length, protected, scope),
                             temperature=temperature, **repair_kw)
        out[scope] = {"tokens": y, "nfe_gen": st.nfe_gen, "nfe_repair": nfe,
                      "retention": retention(prompt, x, y, pos, protected)}
    for k, v in out.items():
        if bool((v["tokens"] == MASK_ID).any()) or v["tokens"].shape[1] != P + gen_length:
            raise RuntimeError(f"{k}: unfinished output")
    return out
