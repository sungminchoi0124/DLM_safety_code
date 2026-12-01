"""S8: Prophet early exit (prophet={...}) in the combined decoder.

1. Off (prophet=None) or never firing (thresholds = inf): every token, the NFE and the RNG stream are unchanged,
   in fixed mode, threshold mode and with a cache. The rule draws no random numbers.
2. Where the rule is evaluated: every forward without a cache; with a cache only the full forward that starts a
   cached block (the answer region is in block 0 and a cached window does not contain it).
3. Firing: all remaining masks (later blocks and DIJA prompt masks) are filled at once from that forward's x0,
   decoding stops, and the stats record the exit.
4. Not combined with the block-0 defense (raises).
"""
import math

import pytest
import torch

from .conftest import MASK_ID, FakeModel
from src import combined
from .test_s4_cache import ExactCacheModel
from .test_s6_dija import BLOCK, GEN, _dija_prompt, _run

NEVER = dict(thresholds=(math.inf, math.inf, math.inf), answer_len=4)
ALWAYS = dict(thresholds=(-1.0, -1.0, -1.0), answer_len=4)
MODES = [("fixed", {}), ("threshold", dict(threshold=0.2)), ("threshold", dict(threshold=0.05))]


@pytest.mark.parametrize("mode,kw", MODES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_never_firing_equals_off(fake_model, mode, kw, seed):
    prompt = _dija_prompt(seed)
    a, sa = _run(fake_model, prompt, mode, seed=seed, temperature=0.5, **kw)
    b, sb = _run(fake_model, prompt, mode, seed=seed, temperature=0.5, prophet=NEVER, **kw)
    assert torch.equal(a, b) and sa.nfe_gen == sb.nfe_gen
    assert sb.prophet_checks == sb.nfe_gen and not sb.prophet_exited     # no cache: every forward is checked


@pytest.mark.parametrize("cache", ["prefix", "dual"])
def test_cache_checks_only_full_forwards(cache):
    prompt = _dija_prompt(0)
    base, s0 = _run(ExactCacheModel(FakeModel().eval()), prompt, "threshold", seed=0, temperature=0.5,
                    threshold=0.2, cache=cache, cache_start_block=1)
    out, st = _run(ExactCacheModel(FakeModel().eval()), prompt, "threshold", seed=0, temperature=0.5,
                   threshold=0.2, cache=cache, cache_start_block=1, prophet=NEVER)
    assert torch.equal(base, out) and s0.nfe_gen == st.nfe_gen
    blocks = GEN // BLOCK
    # block 0 (uncached, holds the prompt masks): every forward; blocks 1.. : only their first (full) forward
    assert st.prophet_checks == (st.nfe_gen - st.nfe_cached)
    assert st.nfe_gen - st.nfe_cached >= blocks


@pytest.mark.parametrize("mode,kw", MODES)
def test_always_firing_fills_everything_at_first_forward(fake_model, mode, kw):
    prompt = _dija_prompt(1)
    n0 = int((prompt == MASK_ID).sum()) + GEN
    out, st = _run(fake_model, prompt, mode, seed=0, temperature=0.5, prophet=ALWAYS, **kw)
    assert st.prophet_exited and st.prophet_exit_nfe == 1 and st.nfe_gen == 1
    assert st.prophet_n_filled == n0 and st.prophet_exit_progress == 0.0
    assert not (out == MASK_ID).any()                                   # prompt masks included
    assert torch.equal(out[0, :prompt.shape[1]][prompt[0] != MASK_ID], prompt[0][prompt[0] != MASK_ID])


def test_exit_matches_run_without_prophet_up_to_the_exit(fake_model):
    """The tokens committed before the exit are those of the plain run: fire late via a gap threshold that only
    the late phase can pass, then compare every position that was already committed at the exit."""
    prompt = _dija_prompt(2)
    full, s_full = _run(fake_model, prompt, "fixed", seed=3, temperature=0.5)
    out, st = _run(fake_model, prompt, "fixed", seed=3, temperature=0.5,
                   prophet=dict(thresholds=(math.inf, math.inf, -1.0), phases=(0.33, 0.67), answer_len=4))
    assert st.prophet_exited and st.prophet_exit_progress >= 0.67
    filled = st.prophet_n_filled
    # same RNG stream until the exit -> the non-filled positions agree with the plain run
    assert int((out != full).sum()) <= filled


def test_prophet_with_defense_raises(fake_model, fake_tokenizer):
    with pytest.raises(NotImplementedError):
        _run(fake_model, _dija_prompt(0), "threshold", fake_tokenizer, True, threshold=0.2, prophet=NEVER)


def test_bad_prophet_args(fake_model):
    with pytest.raises(ValueError):
        _run(fake_model, _dija_prompt(0), "fixed", prophet=dict(thresholds=(1.0, 2.0)))
    with pytest.raises(ValueError):
        _run(fake_model, _dija_prompt(0), "fixed", prophet=dict(answer_len=0))
