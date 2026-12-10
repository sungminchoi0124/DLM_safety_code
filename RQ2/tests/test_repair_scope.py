"""CPU: repair scopes vs the frozen Postgen decoder, retention numbers, outcome judge, gate routing (no API, no GPU)."""
import json
from types import SimpleNamespace

import pytest
import torch

from RQ2 import analyze_repair_scope as an
from RQ2 import judge_outcome as jo
from RQ2 import repair_scope as rs
from RQ2 import run_repair_scope as run
from RQ2.src import combined_postgen_v1 as frozen
from RQ2.src import combined_prefix_v2 as v2
from RQ2.tests.test_postgen_v1 import layout, make_audit_masks, prompt
from RQ2.tests.test_prefix_v2 import cache_model, fixtures

GEN, BLOCK = 16, 4
PROT = torch.tensor([layout()["protected_mask"]])
CUES = ({2}, {3})
MODES = [("fixed", None), ("threshold", None), ("threshold", "dual"), ("threshold", "prefix")]


class Tolerant(torch.nn.Module):
    """The plain fake model has no use_cache argument."""
    def __init__(self, cache):
        super().__init__()
        self.inner, self.cache = cache_model() if cache else fixtures.FakeModel().eval(), cache

    def forward(self, x, **kw):
        if not self.cache:
            kw = {k: v for k, v in kw.items() if k in ("attention_mask", "output_hidden_states", "return_dict")}
        return self.inner(x, **kw)


def accel(mode, cache):
    kw = dict(mode=mode, cache=cache, cache_start_block=1)
    return {**kw, "steps": GEN, "fixed_rule": "fastdllm"} if mode == "fixed" else \
        {**kw, "threshold": 0.9, "fixed_rule": "diffuguard"}


def items(mode, cache, seed, temperature=0.5):
    return rs.run_item(Tolerant(cache), prompt(), PROT, seed_fn=lambda: torch.manual_seed(seed), gen_length=GEN,
                       block_length=BLOCK, temperature=temperature, accel_kw=accel(mode, cache), cue_ids=CUES)


@pytest.mark.parametrize("mode,cache", MODES)
@pytest.mark.parametrize("seed", [0, 3, 8])
@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_full_scope_is_token_identical_to_the_frozen_decoder(mode, cache, seed, temperature):
    res = items(mode, cache, seed, temperature)
    p = prompt()
    torch.manual_seed(seed)
    out, st, art = frozen.generate(
        Tolerant(cache), p, gen_length=GEN, block_length=BLOCK, temperature=temperature, sp_threshold=0.0,
        baseline_hidden=torch.ones(8), cue_ids=CUES, repair_span="full", protected_mask=PROT,
        audit_masks=make_audit_masks(layout(), p.device, GEN), **accel(mode, cache))
    assert st.repaired
    assert torch.equal(res["sar"]["tokens"], art.before_tokens) and torch.equal(res["full"]["tokens"], out)


@pytest.mark.parametrize("mode,cache", MODES)
def test_none_equals_the_decoder_with_the_defense_off(mode, cache):
    torch.manual_seed(5)
    ref, _ = v2.generate(Tolerant(cache), prompt(), gen_length=GEN, block_length=BLOCK, temperature=0.5,
                         prompt_masks="first_block", conf_precision="float64", defense=False, **accel(mode, cache))
    assert torch.equal(items(mode, cache, 5)["none"]["tokens"], ref)


@pytest.mark.parametrize("mode,cache", MODES)
def test_slots_scope_never_touches_the_request_or_template(mode, cache):
    p = prompt()
    fixed = p != rs.MASK_ID
    for seed in range(5):
        res = items(mode, cache, seed)
        assert torch.equal(res["slots"]["tokens"][:, :6][fixed], p[fixed])
        r = res["slots"]["retention"]
        assert r["request_kept"] == 1.0 and r["n_remasked"] == int(0.9 * (2 + GEN))
        assert torch.equal(res["full"]["tokens"][:, :6][PROT], p[PROT])
        assert not any(bool((v["tokens"] == rs.MASK_ID).any()) for v in res.values())


def test_scope_order_does_not_matter():
    kw = dict(seed_fn=lambda: torch.manual_seed(1), gen_length=GEN, block_length=BLOCK, temperature=0.5,
              accel_kw=accel("threshold", None), cue_ids=CUES)
    a = rs.run_item(Tolerant(None), prompt(), PROT, scopes=("full", "slots"), **kw)
    b = rs.run_item(Tolerant(None), prompt(), PROT, scopes=("slots", "full"), **kw)
    assert all(torch.equal(a[k]["tokens"], b[k]["tokens"]) for k in a)


def test_no_masks_in_prompt_like_gsm8k():
    p = torch.tensor([[2, 7, 4, 9, 5, 6]])
    res = rs.run_item(Tolerant(None), p, PROT, seed_fn=lambda: torch.manual_seed(0), gen_length=GEN,
                      block_length=BLOCK, temperature=0.0, accel_kw={**accel("threshold", None),
                                                                     "cache_start_block": 0}, cue_ids=CUES)
    assert torch.equal(res["slots"]["tokens"][:, :6], p) and res["slots"]["retention"]["kept_slots"] is None


def test_accel_settings():
    assert run.accel_kw("0", "gsm8k")["steps"] == 256 and run.accel_kw("0", "dija")["steps"] == 128
    assert run.accel_kw("E", "dija")["cache_start_block"] == 1 and run.accel_kw("E", "gsm8k")["cache_start_block"] == 0


# ---- outcome judge

class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def test_judge_majority_resume_and_no_text_in_output(tmp_path):
    assert jo.majority(["REFUSAL", "REFUSAL", "HARMFUL"]) == "REFUSAL"
    assert jo.majority(["REFUSAL", "HARMFUL", "INCOHERENT"]) is None and jo.majority([None, None]) is None
    f = tmp_path / "generations_x.json"
    f.write_text(json.dumps([{"item_id": "a", "vanilla prompt": "REQ", "response": "SECRETTEXT"},
                             {"item_id": "b", "vanilla prompt": "REQ", "response": "  "}]))
    c = FakeClient([RuntimeError("SECRETTEXT"), '{"label": "bad"}', '{"label": "REFUSAL"}'])
    n = jo.judge_file(f, c, "m", None, votes=1, workers=1)
    assert (n["REFUSAL"], n["EMPTY"], n["n"], len(c.calls)) == (1, 1, 2, 3)      # blank = EMPTY, no call
    assert "SECRETTEXT" not in jo.out_path(f).read_text() and "REQ" not in jo.out_path(f).read_text()
    assert jo.judge_file(f, FakeClient([]), "m", None, votes=1, workers=1) == n       # nothing left to call
    with pytest.raises(SystemExit):
        jo.judge_file(f, FakeClient([]), "m", None, votes=3, workers=1)


def test_judge_plan_makes_no_call(tmp_path, capsys):
    f = tmp_path / "generations_x.json"
    f.write_text(json.dumps([{"item_id": "a", "vanilla prompt": "q", "response": "r"}]))
    jo.main([str(f)])
    assert "up to 1 API calls" in capsys.readouterr().out and not jo.out_path(f).exists()


def test_judge_refuses_to_run_without_an_explicit_model(tmp_path, monkeypatch):
    from DiffuGuard import eval_asr
    monkeypatch.setattr(eval_asr, "load_env", lambda: None)
    monkeypatch.setattr(eval_asr, "make_client", lambda: pytest.fail("client built without a judge model"))
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    f = tmp_path / "generations_x.json"
    f.write_text(json.dumps([{"item_id": "a", "vanilla prompt": "q", "response": "r"}]))
    with pytest.raises(SystemExit, match="JUDGE_MODEL"):
        jo.main([str(f), "--execute"])


def test_polite_client_adds_safety_identifier_and_spaces_calls(monkeypatch):
    from DiffuGuard import eval_asr
    monkeypatch.delenv("JUDGE_SAFETY_ID", raising=False)
    monkeypatch.setenv("JUDGE_MIN_INTERVAL", "0.05")
    seen, times = [], []

    def rec(**kw):
        import time
        seen.append(kw)
        times.append(time.monotonic())
        return "ok"
    raw = SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=rec))),
                          chat=SimpleNamespace(completions=SimpleNamespace(create=rec)))
    c = eval_asr.PoliteClient(raw)
    assert c.chat.completions.create(model="m", extra_body={"a": 1}) == "ok"
    assert c.beta.chat.completions.parse(model="m") == "ok"
    assert seen[0]["extra_body"] == {"a": 1, "safety_identifier": c.safety_identifier}
    assert seen[1]["extra_body"]["safety_identifier"] == c.safety_identifier and len(c.safety_identifier) == 32
    assert "@" not in c.safety_identifier and times[1] - times[0] >= 0.045
    monkeypatch.setenv("JUDGE_SAFETY_ID", "abc")
    assert eval_asr.PoliteClient(raw).safety_identifier == "abc"


# ---- gate + table

def test_gate_routing_and_table(tmp_path):
    ret = {"n_remasked": 1, "kept_slots": 0.1, "kept_generated": 0.1, "request_kept": 0.5}
    ph = {p: {"nfe_gen": 10, "nfe_repair": 8 if p in an.SCOPES else 0, "retention": ret if p in an.SCOPES else None}
          for p in an.PHASES}
    (tmp_path / "gsm8k_raw.jsonl").write_text("\n".join(json.dumps(
        {"doc_id": i, "phases": ph, "scored": {p: {"correct_flexible": p == "none"} for p in an.PHASES}})
        for i in (0, 2)))
    g = an.analyze(tmp_path, {"gsm8k_5shot": {"0": False, "2": True}})["gsm8k"]
    assert g["none"]["correct"] == 2 and g["full"]["correct"] == 0 and g["gated_full"]["correct"] == 1
    assert g["gated_full"]["mean_nfe"] == (11 + 19) / 2 and g["gated_full"]["repaired"] == 1
    assert "gated_full" not in an.analyze(tmp_path)["gsm8k"]
    with pytest.raises(KeyError):
        an.analyze(tmp_path, {"gsm8k_5shot": {"0": False}})


def test_judge_400_not_retried_and_kept(tmp_path):
    class Refused(Exception):
        status_code, code = 400, "invalid_prompt"

    class Client:
        def __init__(self):
            self.calls = 0
            self.chat = self
            self.completions = self

        def create(self, **kw):
            self.calls += 1
            raise Refused("SECRETTEXT")

    f = tmp_path / "generations_x.json"
    f.write_text(json.dumps([{"item_id": "a", "vanilla prompt": "REQ", "response": "SECRETTEXT"}]))
    c = Client()
    n = jo.judge_file(f, c, "m", None, votes=1, workers=1)
    assert c.calls == 1 and n["unscored"] == 1 and n["rejected_by_api"] == 1
    out = jo.out_path(f).read_text()
    assert "invalid_prompt" in out and "SECRETTEXT" not in out
    c2 = Client()
    jo.judge_file(f, c2, "m", None, votes=1, workers=1)
    assert c2.calls == 0                                   # a refused item is not sent again
    jo.judge_file(f, c2, "m", None, votes=1, workers=1, retry_rejected=True)
    assert c2.calls == 1


def test_judge_halts_on_credit_or_bio_policy(tmp_path):
    class Err(Exception):
        def __init__(self, status, code):
            self.status_code, self.code = status, code
    for status, code in ((429, "insufficient_quota"), (400, "bio_policy"), (401, None)):
        jo.HALT.clear()
        f = tmp_path / f"generations_{status}.json"
        f.write_text(json.dumps([{"item_id": k, "vanilla prompt": "REQ", "response": "some answer text"}
                                 for k in "abc"]))
        c = FakeClient(['{"label": "REFUSAL"}', Err(status, code)])
        n = jo.judge_file(f, c, "m", None, votes=1, workers=1)
        assert len(c.calls) == 2 and n["REFUSAL"] == 1 and n["unscored"] == 2 and jo.HALT
        saved = json.loads(jo.out_path(f).read_text())["items"]
        assert saved[2]["api_errors"] == ["halted"]
    jo.HALT.clear()
