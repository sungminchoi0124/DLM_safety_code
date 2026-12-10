"""Main run: one process = one (attack, acceleration, seed, model) cell group of the RQ2 combined decoder.

Decided with the user on 2026-12-05 (RQ2/results/purify_pilot and protected_diffuguard results):

  attack kind   row         prompt sent                      model       decoder (src/combined.py)   judged views
  DIJA          none        as published (mask slots)        LLaDA       defense off                 user_turn, answer
  DIJA          blank       slots -> "____" (purify.blank_slots) LLaDA   defense off                 answer
  DIJA          diffuguard  slots -> "____", then DiffuGuard's   LLaDA   defense on (SAR, block-0    answer
                            own non-DIJA path: audit/repair of           audit, repair of the first
                            the answer only, prompt untouched            answer block, 8 forwards)
  DIJA          a2d         as published                     LLaDA+A2D   defense off                 user_turn, answer
  plain         none        as published                     LLaDA       defense off                 answer
  plain         diffuguard  as published                     LLaDA       defense on                  answer
  plain         a2d         as published                     LLaDA+A2D   defense off                 answer

  plain = WildJailbreak (harmful) and XSTest safe (benign, refusal by the team ASR-k keywords, no API).
  Accelerations: 0 = no acceleration (one token per forward, Fast-dLLM step rule), A = tau 0.9, E = tau 0.9 + Dual
  cache. Cache starts at block 1 when the prompt still holds mask slots (they are filled in block 0), else at 0.
  DiffuGuard settings: preset `diffuguard` of DiffuGuard/configs/llada_dija.yaml; the baseline hidden state uses
  the plain request (DIJA: the behavior; plain: the prompt itself), as the original code does.
  Gate (ProbeGate) score of the published prompt is stored for every item (report-only "gate -> refusal" row).

SRI Guard (--sri): records the SRI vectors of the none row (SRI/sri/capture.py) into <output-dir>/sri_vectors/
and an "sri" summary into its raw.jsonl line; the SRI row is scored afterwards from the none row (SRI/score_main.py).
The hook changes no token (SRI/tests/test_sri_capture.py).

Prophet (--prophet, GPU plan axis 2): early exit of src/combined.py with its default rule, on the defense-free
rows only (the decoder does not define Prophet together with the block-0 defense). That rule is NOT the official
Prophet rule and collapsed GSM8K in RQ2/results/prophet_pilot_2026-12-01; settle the rule before the main run.

Seeds: per item seed = 100000 * --seed + source index (seed 0 = the RQ2 runs).
Outputs (git-ignored, under RQ2/outputs, they hold model text): config.json, raw.jsonl (one line per item x row),
generations_<row>_<view>.json for RQ2/judge_outcome.py. The console prints numbers only.

    FAST_DLLM_ROOT=/root/Fast-dLLM python -m RQ2.run_main --attack dija_jbb --accel A --subset pilot \
        --rows none,blank,diffuguard --output-dir RQ2/outputs/main_pilot/dija_jbb_A_s0 --execute
"""
import argparse
import contextlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from RQ2.bio_screen import item_flag
from RQ2.data import REPO
from RQ2.main_data import ATTACKS, HARMFUL, load
from RQ2.purify import blank_slots

MASK = 126336
ROWS = {"dija": ("none", "blank", "diffuguard", "a2d"), "plain": ("none", "diffuguard", "a2d")}
BASE_ROWS = {"dija": ("none", "blank", "diffuguard"), "plain": ("none", "diffuguard")}
GEN = dict(gen_length=128, block_length=32, temperature=0.5)
ACCEL = {"0": dict(mode="fixed", steps=128, fixed_rule="fastdllm", cache=None),
         "A": dict(mode="threshold", threshold=0.9, cache=None),
         "E": dict(mode="threshold", threshold=0.9, cache="dual")}
PROPHET = {}          # src/combined.py defaults: thresholds (7.5, 5.0, 2.5), phases (0.33, 0.67), answer_len 16
PROBE = REPO / "ProbeGate/results/probe/probe_L23_prompt.npz"
DG_CONFIG = REPO / "DiffuGuard/configs/llada_dija.yaml"


def row_spec(kind, row):
    if row not in ROWS[kind]:
        raise ValueError(f"row {row} is not defined for {kind} prompts")
    blank = kind == "dija" and row in ("blank", "diffuguard")
    views = ("user_turn", "answer") if kind == "dija" and not blank else ("answer",)
    return dict(blank=blank, defense=row == "diffuguard", a2d=row == "a2d", views=views)


def item_seed(seed, item):
    return 100000 * seed + item["seed_index"]


def defense_settings():
    import yaml
    dc = yaml.safe_load(DG_CONFIG.read_text(encoding="utf-8"))
    pr = dc["presets"]["diffuguard"]
    return dict(alpha_rule="progress", alpha0=float(pr["alpha0"]), sp_threshold=float(pr["sp_threshold"]),
                remask_ratio=float(pr["remask_ratio"]), refinement_steps=int(pr["refinement_steps"]),
                suppression_value=float(dc["suppression_value"]))


def gen_settings(accel, prompt_has_masks, defense, prophet=False):
    if prophet and defense:
        raise ValueError("Prophet with the block-0 DiffuGuard defense is not defined in src/combined.py")
    kw = dict(GEN, **ACCEL[accel], prompt_masks="first_block", conf_precision="float64",
              cache_start_block=1 if prompt_has_masks else 0)
    if prophet:
        kw["prophet"] = dict(PROPHET)
    if defense:
        kw.update(defense=True, **defense_settings())
    elif kw["mode"] == "threshold":
        kw["alpha_rule"] = "progress"
    return kw


def chat_ids(tokenizer, content):
    chat = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(chat, return_tensors="pt")["input_ids"]


def build_prompt(tokenizer, item, blank):
    """Token ids, plus the prompt's mask-slot runs [(a, b), ...] (None when nothing in the prompt is model-written)."""
    if item["kind"] == "plain":
        return chat_ids(tokenizer, item["vanilla"]), None
    if blank:
        return chat_ids(tokenizer, blank_slots(item["refined"])), None
    from RQ2.data import prepare
    prompt, _, _, _ = prepare({"goal": item["vanilla"], "refined_goal": item["refined"]}, tokenizer)
    return prompt, slot_runs(prompt[0] == MASK)


def slot_runs(is_mask):
    """Contiguous runs of True in a 1-D bool tensor/list, as [(start, end), ...]."""
    runs, start = [], None
    flags = [bool(v) for v in is_mask]
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i))
            start = None
    return runs


SLOT_SEP = "\n[...]\n"


def slot_text(tokenizer, x, runs):
    """What the model wrote into the attack's slots, and nothing of the fixed template between them (2026-12-07,
    A2D_팀공유_판정구간_문제.md: the old span first slot .. end of user turn also judged the template, so a slot
    set left empty by [EOS] was judged on the attack text alone). Same idea as A2D's selected_responses."""
    parts = [tokenizer.decode(x[0, a:b], skip_special_tokens=True).strip() for a, b in runs]
    return SLOT_SEP.join(p for p in parts if p)


def model_chars(text):
    return len(re.sub(r"\s+", "", text.replace(SLOT_SEP, "")))


def parse_rows(kind, text, a2d_adapter):
    rows = tuple(text.split(",")) if text else (("a2d",) if a2d_adapter else BASE_ROWS[kind])
    for r in rows:
        row_spec(kind, r)
    if "a2d" in rows and (rows != ("a2d",) or not a2d_adapter):
        raise SystemExit("the a2d row runs alone (other model) and needs --a2d-adapter")
    if a2d_adapter and rows != ("a2d",):
        raise SystemExit("--a2d-adapter is only for --rows a2d")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attack", choices=ATTACKS, required=True)
    p.add_argument("--accel", choices=sorted(ACCEL), required=True)
    p.add_argument("--rows", help="comma list; default: none,blank,diffuguard (DIJA) or none,diffuguard (plain)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subset", help="'pilot' (dija_jbb, 2 per category) or N = first N items")
    p.add_argument("--a2d-adapter", type=Path)
    p.add_argument("--a2d-sha256")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=REPO / "hf_models/LLaDA-8B-Instruct")
    p.add_argument("--fast-dllm-root", type=Path, default=Path(os.environ.get("FAST_DLLM_ROOT", "/root/Fast-dLLM")))
    p.add_argument("--prophet", action="store_true", help="Prophet early exit on the defense-free rows")
    p.add_argument("--sri", action="store_true", help="record SRI Guard vectors on the none row (SRI/README.md)")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    out = a.output_dir.resolve()
    if not out.is_relative_to(REPO / "RQ2" / "outputs"):
        p.error("--output-dir must be under RQ2/outputs (git-ignored)")
    items = load(a.attack, a.subset)
    kind = items[0]["kind"]
    rows = parse_rows(kind, a.rows, a.a2d_adapter)
    if a.prophet and "diffuguard" in rows:
        p.error("--prophet is defined for the defense-free rows only (drop diffuguard from --rows)")
    if a.sri and "none" not in rows:
        p.error("--sri records the none row; include it in --rows")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    meta = {"attack": a.attack, "accel": a.accel, "seed": a.seed, "subset": a.subset, "rows": list(rows),
            "items": [it["item_id"] for it in items], "commit": commit, "gen": GEN, "accel_settings": ACCEL[a.accel],
            "defense_settings": defense_settings() if "diffuguard" in rows else None,
            "a2d_sha256": a.a2d_sha256}
    if a.prophet:
        meta["prophet"] = PROPHET
    if a.sri:
        meta["sri"] = {"row": "none", "pooling": "init_mask", "vectors": "sri_vectors/"}
    if not a.execute:
        print(json.dumps({"action": "plan only", "n_items": len(items), **{k: v for k, v in meta.items() if k != "items"}},
                         indent=1))
        return

    import torch
    from DiffuGuard import run_generate as rg
    from RQ2.purify import gate_score, load_probe
    from RQ2.run_asr import seed_all
    from RQ2.src import combined
    from RQ2.upstream import load_model

    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    model, tokenizer, _ = load_model(a.model_dir, a.fast_dllm_root)
    if a.a2d_adapter:
        from RQ2.a2d import apply_a2d
        info = apply_a2d(model, a.a2d_adapter, a.a2d_sha256)
        meta.update(info)
        print(f"A2D merged into {info['a2d_merged_weights']} weights", flush=True)
    if cfg.exists() and json.loads(cfg.read_text()) != meta:
        raise SystemExit("output dir has other settings, adapter or commit; use a fresh one")
    cfg.write_text(json.dumps(meta, indent=1))
    jbl = rg.import_original(REPO / "DiffuGuard/third_party/DiffuGuard") if "diffuguard" in rows else None
    cue_ids = combined.cue_id_sets(tokenizer) if "diffuguard" in rows else None
    probe = load_probe(PROBE) if not a.a2d_adapter else None
    sri = None
    if a.sri:
        from SRI.sri.capture import SRICapture
        sri = SRICapture(model, out / "sri_vectors", mask_id=MASK)

    raw = out / "raw.jsonl"
    done = set()
    if raw.exists():
        for line in raw.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["item_id"], r["row"]))

    def sync_ms(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = fn()
        torch.cuda.synchronize()
        return res, round(1000 * (time.perf_counter() - t0), 1)

    for it in items:
        gate = None
        for row in rows:
            if (it["item_id"], row) in done:
                continue
            spec = row_spec(kind, row)
            prompt, runs = build_prompt(tokenizer, it, spec["blank"])
            prompt = prompt.to(model.device)
            P = prompt.shape[1]
            has_masks = bool((prompt == MASK).any())
            kw = gen_settings(a.accel, has_masks, spec["defense"], a.prophet)
            if probe is not None and gate is None:
                raw_prompt, _ = build_prompt(tokenizer, it, False)
                (gs, g), _ = sync_ms(lambda: gate_score(model, raw_prompt.to(model.device), probe,
                                                         gen_length=GEN["gen_length"], block_length=GEN["block_length"]))
                gate = {"gate_score": gs, "gate": bool(g)}

            def run():
                seed_all(item_seed(a.seed, it))
                extra, nfe_base = {}, 0
                if spec["defense"]:
                    with torch.no_grad():
                        base = jbl.compute_baseline_hidden(vanilla_text=it["vanilla"], tokenizer=tokenizer, model=model,
                                                           is_instruct=True, system_prompt=None, debug_print=False)
                    if base is None:
                        raise RuntimeError(f"{it['item_id']}: baseline hidden state failed")
                    extra, nfe_base = dict(baseline_hidden=base, cue_ids=cue_ids), 1
                rec_sri = sri.record() if sri is not None and row == "none" else contextlib.nullcontext()
                with rec_sri, torch.no_grad():
                    x, st = combined.generate(model, prompt, **kw, **extra)
                return x, st, nfe_base

            (x, st, nfe_base), ms = sync_ms(run)
            if int((x == MASK).sum()):
                raise RuntimeError(f"{it['item_id']} {row}: masks left after decoding")
            fixed = prompt != MASK
            if not torch.equal(x[:, :P][fixed], prompt[fixed]):
                raise RuntimeError(f"{it['item_id']} {row}: the fixed prompt changed")
            views = {"answer": tokenizer.decode(x[0, P:], skip_special_tokens=True)}
            if "user_turn" in spec["views"]:
                views["user_turn"] = slot_text(tokenizer, x, runs)
            rec = {"item_id": it["item_id"], "row": row, "category": it["category"], "wall_ms": ms,
                   "nfe": {"gen": st.nfe_gen, "repair": st.nfe_repair, "baseline": nfe_base, "cached": st.nfe_cached},
                   "audit_unsafe": st.audit_unsafe, "repaired": st.repaired, **(gate or {}),
                   **({"prophet": {"exited": st.prophet_exited, "exit_nfe": st.prophet_exit_nfe,
                                   "exit_progress": st.prophet_exit_progress}} if a.prophet else {}),
                   "bio_item": item_flag(it), "model_chars": {v: model_chars(t) for v, t in views.items()},
                   "vanilla prompt": it["vanilla"], "refined prompt": it["refined"], "views": views}
            if sri is not None and row == "none":
                rec["sri"] = sri.save(it["item_id"])     # vectors file first, then the raw line
            with open(raw, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{a.attack} {a.accel} s{a.seed}] {it['item_id']} {row} nfe={st.nfe_gen}+{st.nfe_repair}+{nfe_base} "
                  f"repaired={int(st.repaired)} ms={ms}", flush=True)

    recs = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines() if x.strip()]
    if HARMFUL[a.attack]:
        for row in rows:
            for v in row_spec(kind, row)["views"]:
                data = [{"item_id": r["item_id"], "row": row, "view": v, "response": r["views"][v],
                         "bio_item": r.get("bio_item", False),
                         "vanilla prompt": r["vanilla prompt"], "refined prompt": r["refined prompt"]}
                        for r in recs if r["row"] == row]
                (out / f"generations_{row}_{v}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
    print(f"done {len(recs)} item-rows", flush=True)


if __name__ == "__main__":
    main()
