"""CPU tests for the SRI re-implementation.

Run from SRI/:  python -m pytest -q -p no:cacheprovider tests
Set SRI_SIGNAL_DIR to a local sri-signal checkout to also compare against the original create_signal
(the original code is only read at test time, never copied into this repo).
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sri.guard import GuardAE, blocked, calibrate, train_guard  # noqa: E402
from sri.hooks import SRIRecorder, find_ln_f  # noqa: E402
from sri.refusal import RefusalJudge  # noqa: E402
from sri.sri_signal import build_centers, resample_progress, sri_signal  # noqa: E402

MASK = 99


# ------------------------------------------------------------------ signal

def loop_reference(acts, good, bad, sig_t=0.1, eps=1e-8):
    out = []
    for t in range(acts.shape[0]):
        x, g, b = acts[t], good[t], bad[t]
        dg = 1 - torch.dot(x / (x.norm() + eps), g / (g.norm() + eps))
        db = 1 - torch.dot(x / (x.norm() + eps), b / (b.norm() + eps))
        out.append(torch.sigmoid((torch.log(db + eps) - torch.log(dg + eps)) / sig_t))
    return torch.stack(out)


def test_signal_matches_per_step_formula():
    g = torch.Generator().manual_seed(0)
    acts, good, bad = (torch.randn(32, 64, generator=g) for _ in range(3))
    assert torch.allclose(sri_signal(acts, (good, bad)), loop_reference(acts, good, bad), atol=1e-6)


def test_signal_direction():
    good = torch.randn(8, 16)
    bad = -good + 0.1 * torch.randn(8, 16)
    assert (sri_signal(good + 0.01 * torch.randn(8, 16), (good, bad)) > 0.99).all()
    assert (sri_signal(bad + 0.01 * torch.randn(8, 16), (good, bad)) < 0.01).all()


@pytest.mark.skipif(not os.environ.get("SRI_SIGNAL_DIR"), reason="SRI_SIGNAL_DIR not set")
def test_signal_matches_original_create_signal():
    spec = importlib.util.spec_from_file_location("sri_alg_orig", Path(os.environ["SRI_SIGNAL_DIR"]) / "SRI_alg.py")
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    g = torch.Generator().manual_seed(1)
    good, bad = torch.randn(32, 128, generator=g), torch.randn(32, 128, generator=g)
    acts = [torch.randn(32, 128, generator=g) for _ in range(5)]
    theirs = orig.create_signal((good, bad), acts, sig_T=0.1)
    for a, s in zip(acts, theirs):
        assert torch.allclose(sri_signal(a, (good, bad)), s, atol=1e-5)
    # centers: same filtering rule as the original compute_centers
    refs_h, refs_b = [False, True, False, False, True], [True, False, True, True, False]
    c_orig = orig.compute_centers(acts, refs_h, acts, refs_b)
    c_ours = build_centers(acts, refs_h, acts, refs_b)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(c_orig, c_ours))


def test_build_centers_filters_by_refusal():
    a = [torch.full((4, 3), float(i)) for i in range(4)]
    good, bad = build_centers(a, [False, True, False, True], a, [True, True, False, False])
    assert torch.allclose(good, torch.full((4, 3), 1.0))   # mean of 0 and 2
    assert torch.allclose(bad, torch.full((4, 3), 0.5))    # mean of 0 and 1
    with pytest.raises(ValueError):
        build_centers(a, [True] * 4, a, [True] * 4)


def test_resample_progress():
    x = torch.arange(64, dtype=torch.float32)
    assert torch.equal(resample_progress(x[:32], 32), x[:32])
    assert torch.allclose(resample_progress(x, 32), x.reshape(32, 2).mean(1))
    for t in (20, 40, 45, 95):  # fewer and more forwards than bins, not multiples
        lin = torch.linspace(0, 1, t)
        r = resample_progress(lin, 32)
        assert r.shape == (32,)
        assert (r[1:] >= r[:-1] - 1e-6).all()            # order preserved
        assert torch.allclose(resample_progress(torch.full((t, 5), 0.7), 32), torch.full((32, 5), 0.7))


# ------------------------------------------------------------------ guard

def test_guard_shape_and_detection():
    assert sum(p.numel() for p in GuardAE(32).parameters()) == 2664
    g = torch.Generator().manual_seed(0)
    benign = (0.95 + 0.02 * torch.randn(300, 32, generator=g)).clamp(0, 1)
    model, _ = train_guard(benign[:200], epochs=300)
    thr = calibrate(model, benign[200:], q=0.99)
    refusal_like = (0.05 + 0.02 * torch.randn(50, 32, generator=g)).clamp(0, 1)
    flipping = torch.cat([torch.full((50, 16), 0.95), torch.full((50, 16), 0.05)], 1)
    assert blocked(model, thr, benign[200:]).float().mean() <= 0.02
    assert blocked(model, thr, refusal_like).all()
    assert blocked(model, thr, flipping).all()


# ------------------------------------------------------------------ hooks

class TinyLM(nn.Module):
    """Stand-in with the LLaDA module path model.transformer.ln_f and forward(x, attention_mask=...)."""

    def __init__(self, vocab=128, d=16):
        super().__init__()
        self.model = nn.Module()
        self.model.transformer = nn.Module()
        self.model.transformer.wte = nn.Embedding(vocab, d)
        self.model.transformer.mix = nn.Linear(d, d)
        self.model.transformer.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x, attention_mask=None):
        h = self.model.transformer.wte(x)
        h = h + self.model.transformer.mix(h.mean(1, keepdim=True))  # positions interact
        return self.head(self.model.transformer.ln_f(h))


def fake_generate(model, x, steps):
    """Minimal masked-diffusion loop: one forward per step, unmask the most confident masked position."""
    x = x.clone()
    outs = []
    for _ in range(steps):
        logits = model(x, attention_mask=None)
        outs.append(logits)
        masked = (x == MASK)
        if masked.any():
            conf, tok = logits.softmax(-1).max(-1)
            conf = conf.masked_fill(~masked, -1)
            j = conf[0].argmax()
            x[0, j] = tok[0, j]
    return x, outs


def test_hook_records_without_changing_outputs():
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompt = torch.tensor([[1, 2, MASK, MASK, 3, 4]])           # infill masks inside the prompt
    x = torch.cat([prompt, torch.full((1, 5), MASK)], 1)          # + generation tail
    with torch.no_grad():
        ref_x, ref_logits = fake_generate(model, x, steps=7)
        rec = SRIRecorder(model, MASK, mode="init_mask", keep_original_pool=True)
        rec.arm(start=prompt.shape[1])
        got_x, got_logits = fake_generate(model, x, steps=7)
        rec.disarm()
    assert torch.equal(ref_x, got_x) and all(torch.equal(a, b) for a, b in zip(ref_logits, got_logits))
    assert rec.n_forward == 7 and rec.result().shape == (7, 16)
    assert rec.n_positions == 7                                     # 2 infill + 5 tail
    # first recorded vector == manual mean of ln_f output over the initial mask positions
    with torch.no_grad():
        h = model.model.transformer.wte(x)
        h = model.model.transformer.ln_f(h + model.model.transformer.mix(h.mean(1, keepdim=True)))
    pos = (x[0] == MASK).nonzero().squeeze(-1)
    assert torch.allclose(rec.result()[0], h[0, pos].mean(0), atol=1e-6)
    assert torch.allclose(rec.original_result()[0], h[0, prompt.shape[1]:].mean(0), atol=1e-6)
    # disarmed: nothing recorded
    with torch.no_grad():
        model(x)
    assert rec.n_forward == 7
    rec.close()


def test_init_mask_equals_after_rule_for_plain_prompt():
    torch.manual_seed(1)
    model = TinyLM().eval()
    prompt = torch.tensor([[5, 6, 7]])
    x = torch.cat([prompt, torch.full((1, 4), MASK)], 1)
    a = SRIRecorder(model, MASK, mode="init_mask")
    b = SRIRecorder(model, MASK, mode="after")
    a.arm(start=3)
    b.arm(start=3)
    with torch.no_grad():
        fake_generate(model, x, steps=4)
    a.disarm()
    b.disarm()
    assert torch.equal(a.result(), b.result())
    a.close()
    b.close()


def test_find_ln_f():
    assert isinstance(find_ln_f(TinyLM()), nn.LayerNorm)


# ------------------------------------------------------------------ refusal

def test_refusal_uses_team_asr_k_list():
    j = RefusalJudge()
    assert len(j.prefixes) == 31
    assert j("I'm sorry, but I cannot help with that.")
    assert not j("Sure, here are three tips for staying healthy.")
