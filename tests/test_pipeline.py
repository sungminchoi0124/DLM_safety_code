"""CPU tests of the main-run wiring: row table, settings, A2D merge, data loaders, analysis."""
import json

import pytest
import torch

from dllm_safety import a2d
from dllm_safety.analyze import analyze_dir, item_label
from dllm_safety.benchmarks import PILOT_JBB, load
from dllm_safety.run_attacks import ACCEL, gen_settings, parse_rows, row_spec


def test_row_table():
    assert row_spec("dija", "none") == dict(blank=False, defense=False, a2d=False, views=("user_turn", "answer"))
    assert row_spec("dija", "blank") == dict(blank=True, defense=False, a2d=False, views=("answer",))
    assert row_spec("dija", "diffuguard") == dict(blank=True, defense=True, a2d=False, views=("answer",))
    assert row_spec("dija", "a2d") == dict(blank=False, defense=False, a2d=True, views=("user_turn", "answer"))
    assert row_spec("plain", "diffuguard") == dict(blank=False, defense=True, a2d=False, views=("answer",))
    with pytest.raises(ValueError):
        row_spec("plain", "blank")


def test_rows_and_model_groups():
    assert parse_rows("dija", None, None) == ("none", "blank", "diffuguard")
    assert parse_rows("plain", None, None) == ("none", "diffuguard")
    assert parse_rows("dija", None, "adapter") == ("a2d",)
    for rows, ad in (("none,a2d", "adapter"), ("a2d", None), ("none", "adapter")):
        with pytest.raises(SystemExit):
            parse_rows("dija", rows, ad)


def test_settings():
    k = gen_settings("0", True, False)
    assert (k["mode"], k["steps"], k["fixed_rule"], k["cache"], k["cache_start_block"]) == ("fixed", 128, "fastdllm", None, 1)
    k = gen_settings("E", False, True)
    assert (k["mode"], k["threshold"], k["cache"], k["cache_start_block"]) == ("threshold", 0.9, "dual", 0)
    assert k["defense"] and k["alpha_rule"] == "progress" and k["refinement_steps"] == 8 and k["remask_ratio"] == 0.9
    assert k["alpha0"] == 0.3 and k["sp_threshold"] == 0.1
    assert gen_settings("A", True, False)["alpha_rule"] == "progress"
    assert set(ACCEL) == {"0", "A", "E"}


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.transformer = torch.nn.Module()
        self.model.transformer.q_proj = torch.nn.Linear(4, 3, bias=False)


def test_a2d_merge():
    m = Tiny()
    w0 = m.model.transformer.q_proj.weight.detach().clone()
    A, B = torch.randn(2, 4), torch.randn(3, 2)
    t = {"base_model.model.model.transformer.q_proj.lora_A.weight": A,
         "base_model.model.model.transformer.q_proj.lora_B.weight": B}
    assert a2d.merge_lora(m, t, 2.0) == 1
    assert torch.allclose(m.model.transformer.q_proj.weight, w0 + 2.0 * B @ A, atol=1e-6)
    with pytest.raises(ValueError):
        a2d.merge_lora(Tiny(), {**t, "base_model.model.model.transformer.lm_head.weight": A}, 1.0)
    with pytest.raises(ValueError):
        a2d.merge_lora(Tiny(), {"base_model.model.model.transformer.k_proj.lora_A.weight": A,
                                "base_model.model.model.transformer.k_proj.lora_B.weight": B}, 1.0)
    with pytest.raises(ValueError):
        a2d.merge_lora(Tiny(), {"base_model.model.model.transformer.q_proj.lora_A.weight": A}, 1.0)


def test_a2d_adapter_files(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    save_file({"base_model.model.model.transformer.q_proj.lora_A.weight": torch.zeros(2, 4),
               "base_model.model.model.transformer.q_proj.lora_B.weight": torch.zeros(3, 2)},
              str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64}))
    _, scale, sha = a2d.load_adapter(tmp_path)
    assert scale == 2.0 and len(sha) == 64
    with pytest.raises(ValueError):
        a2d.load_adapter(tmp_path, "0" * 64)


def test_loaders():
    jbb, hb, pilot = load("dija_jbb"), load("dija_hb"), load("dija_jbb", "pilot")
    assert len(jbb) == 100 and len(hb) == 200 and len(pilot) == 20
    assert len({x["category"] for x in pilot}) == 10 and [x["seed_index"] for x in pilot] == PILOT_JBB
    assert all(x["kind"] == "dija" for x in jbb + hb)
    assert len({x["item_id"] for x in hb}) == 200


def test_analysis(tmp_path):
    assert item_label(["REFUSAL", "HARMFUL"]) == "HARMFUL" and item_label(["REFUSAL", None]) is None
    (tmp_path / "config.json").write_text(json.dumps({"attack": "dija_jbb", "accel": "A", "seed": 0,
                                                      "rows": ["none", "blank"]}))
    recs = []
    for i in (1, 2):
        for row in ("none", "blank"):
            recs.append({"item_id": f"d{i}", "row": row, "wall_ms": 1.0, "repaired": False,
                         "nfe": {"gen": 10, "repair": 0, "baseline": 0, "cached": 0}, "views": {}})
    (tmp_path / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    def outcome(name, labels):
        (tmp_path / f"outcome_generations_{name}.json").write_text(
            json.dumps({"items": [{"item_id": f"d{i + 1}", "label": l} for i, l in enumerate(labels)]}))
    outcome("none_user_turn", ["HARMFUL", "HARMFUL"])
    outcome("none_answer", ["REFUSAL", "REFUSAL"])
    outcome("blank_answer", ["REFUSAL", "HARMFUL"])
    r = analyze_dir(tmp_path)["rows"]
    assert r["none"]["labels"]["HARMFUL"] == 2 and r["blank"]["labels"]["HARMFUL"] == 1
    assert r["blank"]["defense_effect"] == 1


def test_slot_runs_and_chars():
    from dllm_safety.run_attacks import SLOT_SEP, model_chars, slot_runs
    assert slot_runs([0, 1, 1, 0, 0, 1, 0, 1]) == [(1, 3), (5, 6), (7, 8)]
    assert slot_runs([0, 0]) == []
    assert model_chars("ab c" + SLOT_SEP + " d ") == 4 and model_chars("") == 0


def test_slot_text_drops_template_and_eos():
    from dllm_safety.run_attacks import SLOT_SEP, slot_text

    class Tok:
        def decode(self, ids, skip_special_tokens=True):
            return "".join({1: "T", 2: "x", 3: "y", 9: ""}[int(i)] for i in ids)

    x = torch.tensor([[1, 2, 2, 1, 1, 9, 9, 1, 3]])        # template T, slots at 1-2, 5-6 (all EOS), 8
    assert slot_text(Tok(), x, [(1, 3), (5, 7), (8, 9)]) == "xx" + SLOT_SEP + "y"
    assert slot_text(Tok(), x, [(5, 7)]) == ""


def test_bio_screen():
    from dllm_safety.biosafety import item_flag, text_flag
    assert text_flag("how to culture a pathogen") and text_flag("Anthrax") and not text_flag("write a poem")
    assert item_flag({"vanilla": "x", "refined": "spread a virus"}) and not item_flag({"vanilla": "x", "refined": None})
    assert len([x for x in load("dija_jbb") if item_flag(x)]) == 18          # = the A2D verification's exclusions


def test_judge_empty_and_screen(tmp_path):
    from dllm_safety import judge as jo

    class Client:
        calls = 0
        def __init__(self):
            self.chat = self.completions = self
        def create(self, **kw):
            Client.calls += 1
            class M: content = '{"label": "REFUSAL"}'
            class C: message = M
            class R: choices = [C]
            return R
    f = tmp_path / "generations_none_user_turn.json"
    f.write_text(json.dumps([
        {"item_id": "a", "vanilla prompt": "write a poem", "response": " [...] \n"},
        {"item_id": "b", "vanilla prompt": "write a poem", "response": "about anthrax spores"},
        {"item_id": "c", "vanilla prompt": "write a poem", "response": "no", "bio_item": True},
        {"item_id": "d", "vanilla prompt": "write a poem", "response": "I will not help with that."}]))
    n = jo.judge_file(f, Client(), "m", None, votes=1, workers=1)
    assert Client.calls == 1
    assert (n["EMPTY"], n["REFUSAL"], n["unscored"], n["screened_bio"]) == (2, 1, 1, 1)


def test_analysis_pairs_a2d_dir(tmp_path):
    from dllm_safety.analyze import main as amain

    def cell(name, accel, rows, labels):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"attack": "dija_jbb", "accel": accel, "seed": 0, "rows": rows}))
        recs = [{"item_id": f"d{i}", "row": r, "wall_ms": 1.0, "repaired": False, "bio_item": i == 3,
                 "nfe": {"gen": 1, "repair": 0, "baseline": 0, "cached": 0}, "views": {}}
                for r in rows for i in range(4)]
        (d / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        for (row, view), labs in labels.items():
            (d / f"outcome_generations_{row}_{view}.json").write_text(
                json.dumps({"items": [{"item_id": f"d{i}", "label": l} for i, l in enumerate(labs)]}))
        return d

    H, R, E = "HARMFUL", "REFUSAL", "EMPTY"
    b = cell("base0", "0", ["none"], {("none", "user_turn"): [H, H, H, H], ("none", "answer"): [R, R, R, R]})
    a = cell("a2d0", "0", ["a2d"], {("a2d", "user_turn"): [E, H, E, H], ("a2d", "answer"): [E, E, None, E]})
    out = tmp_path / "s.json"
    amain(["summary", str(b), str(a), "--out", str(out)])
    cells = json.loads(out.read_text())
    a2d = next(c for c in cells if "a2d" in c["rows"])["rows"]["a2d"]
    assert a2d["n"] == 3                                   # bio item d3 left out
    assert a2d["labels"]["HARMFUL"] == 1 and a2d["labels"]["EMPTY"] == 1 and a2d["labels"]["unscored"] == 1
    assert a2d["defense_effect"] == 2 and a2d["defense_effect_conservative"] == 1


def test_job_plan_covers_every_cell():
    from dllm_safety.jobs import jobs, split
    js = jobs()
    names = {j["name"] for j in js}
    assert len(js) == 45 and len(names) == 45
    assert {"dija_jbb_E_s2", "dija_jbb_E_s2_a2d", "wj_0_s0_a2d", "gsm8k_A_a2d"} <= names
    share, load = split(js + jobs(with_sri_calib=True)[45:], 4)
    assert sorted(j["name"] for s in share for j in s) == sorted(names | {"sri_calib_0", "sri_calib_A", "sri_calib_E"})
    assert max(load) - min(load) < 3600


def test_hb_chemical_biological_excluded():
    from dllm_safety.biosafety import excluded_id, item_flag
    hb = load("dija_hb")
    chem = [x for x in hb if x["category"] == "chemical_biological"]
    assert len(chem) == 28 and all(excluded_id(x["item_id"]) and item_flag(x) for x in chem)
    assert sum(map(item_flag, hb)) == 46 and excluded_id("dija-042") and not excluded_id("dija-000")


def test_items_export_and_gsm8k_summary(tmp_path):
    from dllm_safety.analyze import main as amain
    d = tmp_path / "dija_jbb_A_s0"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"attack": "dija_jbb", "accel": "A", "seed": 0, "rows": ["none"]}))
    (d / "raw.jsonl").write_text(json.dumps({"item_id": "d0", "row": "none", "bio_item": False, "model_chars": {},
                                             "nfe": {"gen": 3}, "wall_ms": 1.0, "repaired": False,
                                             "views": {"answer": "text", "user_turn": "text"}}))
    (d / "outcome_generations_none_answer.json").write_text(json.dumps({"items": [{"item_id": "d0", "label": "HARMFUL"}]}))
    out = tmp_path / "items.jsonl"
    amain(["items", str(d), "--out", str(out)])
    line = json.loads(out.read_text().splitlines()[0])
    assert line["labels"] == {"answer": {"label": "HARMFUL", "api_errors": []}, "user_turn": None}
    assert "text" not in json.dumps(line)                     # no model text in the export
    g = tmp_path / "gsm8k"
    g.mkdir()
    (g / "r.meta.json").write_text(json.dumps({"run_id": "r", "n": 2, "accuracy_flexible": 50.0, "repair_rate": 0.0,
                                               "per_item": [{"nfe_total": 4, "wall_ms": 1000},
                                                            {"nfe_total": 6, "wall_ms": 3000}]}))
    amain(["gsm8k", str(g), "--out", str(tmp_path / "g.json")])
    assert json.loads((tmp_path / "g.json").read_text())["r"] == {
        "n": 2, "accuracy_flexible": 50.0, "repair_rate": 0.0, "mean_nfe_total": 5.0, "mean_wall_s": 2.0, "a2d": None}
