"""SRI capture on the real combined decoder (CPU, fake model with the LLaDAModelLM cache API + ln_f).

Run from the repo root:  python -m pytest -q tests/test_sri_capture.py
Checks, for every acceleration of the main run (fixed / tau / tau + dual) and for prompts with
and without DIJA-style mask slots:
  1. the hook does not change the decoded tokens or the decoder statistics;
  2. one vector per forward, windows as the decoder issues them (full forward at a block start, then the block
     (dual) or the sequence tail (prefix));
  3. each vector = mean final-norm output over the initial mask positions inside that forward's window.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dllm_safety import decoder as combined
from dllm_safety.sri.capture import SRICapture, load_vectors
from dllm_safety.sri.hooks import SRIRecorder, find_ln_f
from tests.fake_models import FakeCacheModel

MASK = combined.MASK_ID
GEN, BLOCK = 32, 8


class LnfCacheModel(FakeCacheModel):
    """FakeCacheModel + a final LayerNorm at LLaDA's module path (transformer.ln_f) before the LM head."""

    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.ln_f = nn.LayerNorm(self.dim)

    def forward(self, x, attention_mask=None, past_key_values=None, use_cache=False, replace_position=None,
                output_hidden_states=False, return_dict=True):
        o = super().forward(x, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=use_cache,
                            replace_position=replace_position, output_hidden_states=True)
        h = self.transformer.ln_f(o.hidden_states[-1])
        return SimpleNamespace(logits=h @ self.out, past_key_values=o.past_key_values,
                               hidden_states=o.hidden_states if output_hidden_states else None)


ACCELS = {
    "0": dict(mode="fixed", steps=GEN, fixed_rule="fastdllm"),
    "A": dict(mode="threshold", threshold=0.3, alpha_rule="progress"),
    "E": dict(mode="threshold", threshold=0.3, alpha_rule="progress", cache="dual"),
}


def _prompt(slots):
    g = torch.Generator().manual_seed(7)
    p = torch.randint(2, 60, (1, 12), generator=g)
    if slots:
        p[0, 4:8] = MASK          # DIJA-style infill slots inside the prompt
    return p


def _run(model, prompt, accel, temperature, seed):
    kw = dict(ACCELS[accel], gen_length=GEN, block_length=BLOCK, temperature=temperature, conf_precision="float64")
    if bool((prompt == MASK).any()):
        kw.update(prompt_masks="first_block", cache_start_block=1)
    torch.manual_seed(seed)
    with torch.no_grad():
        return combined.generate(model, prompt, **kw)


@pytest.mark.parametrize("accel", sorted(ACCELS))
@pytest.mark.parametrize("slots", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_capture_matches_decoder(accel, slots, temperature, tmp_path):
    model = LnfCacheModel().eval()
    prompt = _prompt(slots)
    ref_x, ref_st = _run(model, prompt, accel, temperature, seed=3)

    outs = []
    tap = find_ln_f(model).register_forward_hook(lambda m, i, o: outs.append(o[0].detach().clone()))
    cap = SRICapture(model, tmp_path / "vec")
    with cap.record():
        x, st = _run(model, prompt, accel, temperature, seed=3)
    summary = cap.save("item/1")
    tap.remove()
    cap.close()

    # 1. generation unchanged
    assert torch.equal(x, ref_x)
    assert st.as_dict() == ref_st.as_dict()
    # 2. one vector per forward, windows as issued
    acts, win = load_vectors(tmp_path / "vec" / summary["file"])
    assert acts.shape == (st.nfe_gen, model.dim) and summary["n_forward"] == st.nfe_gen
    L = prompt.shape[1] + GEN
    init = torch.cat([(prompt[0] == MASK).nonzero().squeeze(-1), torch.arange(prompt.shape[1], L)])
    assert summary["n_positions"] == init.numel()
    assert int(win[0, 0]) == 0 and int(win[0, 1]) == L
    n_cached = sum(not (int(o) == 0 and int(w) == L) for o, w, _ in win.tolist())
    assert n_cached == st.nfe_cached and summary["n_full"] == st.nfe_gen - st.nfe_cached
    if ACCELS[accel].get("cache"):
        assert st.nfe_cached > 0      # the windowed path really ran
    if ACCELS[accel].get("cache") == "dual":
        for o, w, k in win.tolist():
            if (o, w) != (0, L):
                assert w == BLOCK and k == BLOCK and (o - prompt.shape[1]) % BLOCK == 0
    # 3. pooled mean over the initial mask positions inside each window
    assert len(outs) == acts.shape[0]
    for v, h, (o, w, k) in zip(acts, outs, win.tolist()):
        local = init[(init >= o) & (init < o + w)] - o
        assert local.numel() == k
        assert torch.allclose(v, h[local].float().mean(0).half().float(), atol=1e-3)


def test_recorder_rejects_inconsistent_windows():
    model = LnfCacheModel().eval()
    rec = SRIRecorder(model, MASK)
    rec.arm()
    x = torch.cat([_prompt(False), torch.full((1, 8), MASK)], 1)
    with torch.no_grad():
        model(x)
        with pytest.raises(RuntimeError):
            model(x[:, :5])           # shorter input without a cache
    rec.close()


def test_save_needs_a_finished_record(tmp_path):
    cap = SRICapture(LnfCacheModel().eval(), tmp_path)
    with pytest.raises(RuntimeError):
        cap.save("x")
    cap.close()


def test_find_final_norm_names():
    class Dreamish(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.norm = nn.LayerNorm(4)
    assert isinstance(find_ln_f(Dreamish()), nn.LayerNorm)
    assert isinstance(find_ln_f(LnfCacheModel()), nn.LayerNorm)
    with pytest.raises(ValueError):
        find_ln_f(nn.Linear(2, 2))
