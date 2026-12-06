"""CPU: the wrapper changes only protected_index of the ORIGINAL generate() (fake model)."""
import importlib.util

import pytest
import torch

from RQ2 import run_protected_diffuguard as rp
from RQ2.tests.test_prefix_v2 import fixtures

spec = importlib.util.spec_from_file_location(
    "gfl_original", rp.REPO / "DiffuGuard/third_party/DiffuGuard/utility/generate_function_llada.py")
gfl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gfl)
M = fixtures.MASK_ID
PROMPT = torch.cat([torch.arange(2, 22), torch.full((8,), M), torch.arange(22, 32)]).unsqueeze(0)
FIXED = PROMPT[0] != M


def run(row, seed, threshold=-1.0):
    def original(input_ids, **kw):
        return gfl.generate(prompt=input_ids, **kw)
    torch.manual_seed(seed)
    return rp.wrap_generate(original, row, M)(
        input_ids=PROMPT, model=fixtures.FakeModel().eval(), tokenizer=fixtures.FakeTokenizer(), steps=16,
        gen_length=16, block_length=16, temperature=0.5, cfg_scale=0.0, mask_id=M, remasking="adaptive_step",
        alpha0=0.3, sp_mode="hidden", sp_threshold=threshold, baseline_hidden=torch.ones(8), refinement_steps=8,
        remask_ratio=0.9, fill_all_masks=True, protected_index=torch.zeros_like(PROMPT, dtype=torch.bool))


@pytest.mark.parametrize("seed", range(5))
def test_protect_keeps_the_prompt_and_leaves_no_masks(seed):
    out = run("protect", seed)
    assert torch.equal(out[0, :PROMPT.shape[1]][FIXED], PROMPT[0][FIXED]) and not bool((out == M).any())
    assert rp.prompt_kept(PROMPT[0].tolist(), out[0].tolist(), M) == 1.0
    assert rp.prompt_kept(PROMPT[0].tolist(), run("original", seed)[0].tolist(), M) < 0.6


@pytest.mark.parametrize("seed", range(5))
def test_generation_before_the_repair_is_identical(seed):
    assert torch.equal(run("protect", seed, threshold=99.0), run("original", seed, threshold=99.0))


def test_protect_still_rewrites_slots_and_answer():
    changed = [float((run("protect", s)[0, 20:28] != run("protect", s, 99.0)[0, 20:28]).float().mean())
               for s in range(10)]
    assert sum(changed) / len(changed) > 0.5


def test_rq1_reference_hashes():
    assert len(rp.rq1_hashes("vanilla")) == 100 and len(rp.rq1_hashes("original")) == 100
    assert rp.rq1_hashes("protect") == {}
