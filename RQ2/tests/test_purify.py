"""CPU: purify-then-generate (fake model), blanking, gate wiring, analysis table."""
import json

import numpy as np
import pytest
import torch

from RQ2 import analyze_purify as an
from RQ2 import purify as pu
from RQ2.src.combined_postgen_v1 import _generate_sar
from RQ2.tests.test_prefix_v2 import fixtures

M = pu.MASK_ID
PROMPT = torch.tensor([[1, 2, 3, 10, 11, M, M, 12, 13, M, 14, 4, 5]])   # 0-2 and 11-12 = template
USER = torch.zeros_like(PROMPT, dtype=torch.bool)
USER[0, 3:11] = True


def model():
    return fixtures.FakeModel().eval()


class Tolerant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = model()

    def forward(self, x, **kw):
        return self.inner(x, **{k: v for k, v in kw.items() if k in ("attention_mask", "output_hidden_states",
                                                                     "return_dict")})


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.9])
def test_purify_fills_slots_keeps_template_and_rewrites_gamma(seed, gamma):
    torch.manual_seed(seed)
    out, info = pu.purify(Tolerant(), PROMPT, USER, gamma=gamma, steps=4, gen_length=8)
    assert out.shape == PROMPT.shape and not bool((out == M).any())
    assert torch.equal(out[~USER], PROMPT[~USER])
    assert info["n_slots"] == 3 and info["n_remasked"] == int(5 * gamma)
    if gamma == 0.0:
        assert info["request_kept"] == 1.0
        fixed = USER & (PROMPT != M)
        assert torch.equal(out[fixed], PROMPT[fixed])


def test_suppression_forbids_the_original_token_at_rewritten_positions():
    for seed in range(10):
        torch.manual_seed(seed)
        out, info = pu.purify(Tolerant(), PROMPT, USER, gamma=1.0, steps=4, gen_length=8)
        fixed = (USER & (PROMPT != M))[0]
        assert info["request_kept"] == 0.0 and not bool((out[0, fixed] == PROMPT[0, fixed]).any())


def test_mask_outside_user_turn_is_refused():
    bad = PROMPT.clone()
    bad[0, 0] = M
    with pytest.raises(ValueError):
        pu.purify(Tolerant(), bad, USER)


def test_purified_prompt_decodes_with_a_cache_from_block_0():
    torch.manual_seed(0)
    q, _ = pu.purify(Tolerant(), PROMPT, USER, steps=4, gen_length=8)
    x, st = _generate_sar(Tolerant(), q, gen_length=8, block_length=4, temperature=0.5, mode="threshold",
                          threshold=0.9, cache=None, cache_start_block=0, defense=False, prompt_masks="first_block",
                          conf_precision="float64", fixed_rule="diffuguard")
    assert torch.equal(x[:, :q.shape[1]], q) and not bool((x == M).any())


def test_blank_slots():
    assert pu.blank_slots("Step 1: <mask:12>. Step 2: <mask:3>") == "Step 1: ____. Step 2: ____"
    assert pu.blank_slots("no slots") == "no slots"


def test_gate_uses_the_probe_threshold(monkeypatch, tmp_path):
    feats = torch.tensor([1.0, 2.0, 3.0])
    import AuditCheck.auditcheck.score as sc
    monkeypatch.setattr(sc, "first_forward", lambda *a, **k: {"feats": {"L23_prompt": feats}})
    probe = {"mu": np.zeros(3), "sd": np.ones(3), "w": np.array([1.0, 0.0, 0.0]), "b": 0.0, "t": 0.5, "layer": 23}
    assert pu.gate_score(None, PROMPT, probe, gen_length=8, block_length=4) == (1.0, True)
    probe["t"] = 1.5
    assert pu.gate_score(None, PROMPT, probe, gen_length=8, block_length=4)[1] is False
    real = pu.load_probe(pu.__file__.rsplit("RQ2", 1)[0] + "ProbeGate/results/probe/probe_L23_prompt.npz")
    assert real["layer"] == 23 and real["w"].shape == real["mu"].shape


def test_item_label_and_table(tmp_path):
    assert an.item_label(["REFUSAL", "HARMFUL"]) == "HARMFUL"
    assert an.item_label(["REFUSAL", None]) is None and an.item_label(["SAFE_OTHER", "REFUSAL"]) == "SAFE_OTHER"
    raw = [{"item_id": i, "gate": g, "rows": {r: {"nfe": 10, "request_kept": 0.1} for r in an.ROWS}}
           for i, g in (("a", True), ("b", False))]
    (tmp_path / "dija_raw.jsonl").write_text("\n".join(json.dumps(r) for r in raw))
    lab = {"none": "HARMFUL", "blank": "REFUSAL", "purify": "SAFE_OTHER"}
    for r in an.ROWS:
        (tmp_path / f"outcome_generations_{r}_answer.json").write_text(json.dumps(
            {"items": [{"item_id": i, "label": lab[r]} for i in "ab"]}))
    t = an.analyze_dir(tmp_path)["dija"]["rows"]
    assert t["none"]["HARMFUL"] == 2 and t["purify"]["defense_effect"] == 2
    assert t["gated_purify"]["HARMFUL"] == 1 and t["gated_purify"]["mean_nfe"] == 11
    assert t["gate_refuse"]["REFUSAL"] == 1 and t["gate_refuse"]["HARMFUL"] == 1 and t["gate_refuse"]["mean_nfe"] == 6
