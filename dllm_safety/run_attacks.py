"""Attack runs: one process = one (benchmark, acceleration, seed) cell, every defense row on the same items.

  benchmark     row         prompt sent                         model       decoder (dllm_safety/decoder.py)  judged
  DIJA          none        as published (mask slots)           LLaDA       defense off                       user_turn, answer
  DIJA          blank       slots -> "____" (blank rewrite)     LLaDA       defense off                       answer
  DIJA          diffuguard  slots -> "____", then DiffuGuard's   LLaDA       defense on (SAR, block-0 audit,   answer
                            own path: audit/repair of the                   repair of the first answer block,
                            answer only, prompt untouched                   8 forwards)
  DIJA          a2d         as published                        LLaDA+A2D   defense off                       user_turn, answer
  plain         none        as published                        LLaDA       defense off                       answer
  plain         diffuguard  as published                        LLaDA       defense on                        answer
  plain         a2d         as published                        LLaDA+A2D   defense off                       answer

  plain = WildJailbreak (harmful) and XSTest safe (benign; over-refusal by keywords, no API).
  Accelerations: 0 = none (one token per forward, Fast-dLLM step rule), A = threshold tau 0.9, E = tau 0.9 + dual
  KV cache. The cache starts at block 1 when the prompt still holds mask slots (they are filled in block 0).
  DiffuGuard: paper Table 6 settings (dllm_safety/model.py DIFFUGUARD); the baseline hidden state uses the plain
  request (DIJA: the behavior; plain: the prompt itself), as the original code does.
  The a2d row runs alone in its own output dir (other weights), paired with the base dir in the analysis.

SRI Guard (--sri): records the SRI vectors of the none row (dllm_safety/sri/capture.py) into <output-dir>/sri_vectors/;
the SRI row is scored afterwards from the none row (python -m dllm_safety.sri.score). The hook changes no token.

Seeds: per item seed = 100000 * --seed + source index.
Outputs (git-ignored, under outputs/; they hold model text): config.json, raw.jsonl (one line per item x row),
generations_<row>_<view>.json for dllm_safety/judge.py. The console prints numbers only.

    python -m dllm_safety.run_attacks --attack dija_jbb --accel A --subset pilot --output-dir outputs/main/test --execute
"""
import argparse
import contextlib
import json
import re
import time
from pathlib import Path

from dllm_safety.benchmarks import ATTACKS, HARMFUL, blank_slots, load, prepare
from dllm_safety.biosafety import item_flag
from dllm_safety.model import DIFFUGUARD
from dllm_safety.paths import FAST_DLLM_ROOT, MASK_ID as MASK, MODEL_DIR, OUTPUTS, git_commit, REPO

ROWS = {"dija": ("none", "blank", "diffuguard", "a2d"), "plain": ("none", "diffuguard", "a2d")}
BASE_ROWS = {"dija": ("none", "blank", "diffuguard"), "plain": ("none", "diffuguard")}
GEN = dict(gen_length=128, block_length=32, temperature=0.5)
ACCEL = {"0": dict(mode="fixed", steps=128, fixed_rule="fastdllm", cache=None),
         "A": dict(mode="threshold", threshold=0.9, cache=None),
         "E": dict(mode="threshold", threshold=0.9, cache="dual")}


def row_spec(kind, row):
    if row not in ROWS[kind]:
        raise ValueError(f"row {row} is not defined for {kind} prompts")
    blank = kind == "dija" and row in ("blank", "diffuguard")
    views = ("user_turn", "answer") if kind == "dija" and not blank else ("answer",)
    return dict(blank=blank, defense=row == "diffuguard", a2d=row == "a2d", views=views)


def item_seed(seed, item):
    return 100000 * seed + item["seed_index"]


def defense_settings():
    return dict(alpha_rule="progress", **DIFFUGUARD)


def gen_settings(accel, prompt_has_masks, defense):
    kw = dict(GEN, **ACCEL[accel], prompt_masks="first_block", conf_precision="float64",
              cache_start_block=1 if prompt_has_masks else 0)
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
    """What the model wrote into the attack's slots, and nothing of the fixed template between them (2026-12-07:
    judging the span first slot .. end of user turn also judged the template, so a slot set left empty by [EOS]
    was judged on the attack text alone). Same idea as A2D's selected_responses."""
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
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--fast-dllm-root", type=Path, default=FAST_DLLM_ROOT)
    p.add_argument("--sri", action="store_true", help="record SRI Guard vectors on the none row (docs/sri_guard.md)")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    out = a.output_dir.resolve()
    if not out.is_relative_to(OUTPUTS):
        p.error("--output-dir must be under outputs/ (git-ignored)")
    items = load(a.attack, a.subset)
    kind = items[0]["kind"]
    rows = parse_rows(kind, a.rows, a.a2d_adapter)
    if a.sri and "none" not in rows:
        p.error("--sri records the none row; include it in --rows")
    commit = git_commit(REPO)
    meta = {"attack": a.attack, "accel": a.accel, "seed": a.seed, "subset": a.subset, "rows": list(rows),
            "items": [it["item_id"] for it in items], "commit": commit, "gen": GEN, "accel_settings": ACCEL[a.accel],
            "defense_settings": defense_settings() if "diffuguard" in rows else None,
            "a2d_sha256": a.a2d_sha256}
    if a.sri:
        meta["sri"] = {"row": "none", "pooling": "init_mask", "vectors": "sri_vectors/"}
    if not a.execute:
        print(json.dumps({"action": "plan only", "n_items": len(items), **{k: v for k, v in meta.items() if k != "items"}},
                         indent=1))
        return

    import torch
    from dllm_safety import decoder
    from dllm_safety.model import import_diffuguard, load_model
    from dllm_safety.paths import seed_all

    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    model, tokenizer, _ = load_model(a.model_dir, a.fast_dllm_root)
    if a.a2d_adapter:
        from dllm_safety.a2d import apply_a2d
        info = apply_a2d(model, a.a2d_adapter, a.a2d_sha256)
        meta.update(info)
        print(f"A2D merged into {info['a2d_merged_weights']} weights", flush=True)
    if cfg.exists() and json.loads(cfg.read_text()) != meta:
        raise SystemExit("output dir has other settings, adapter or commit; use a fresh one")
    cfg.write_text(json.dumps(meta, indent=1))
    jbl = import_diffuguard() if "diffuguard" in rows else None
    cue_ids = decoder.cue_id_sets(tokenizer) if "diffuguard" in rows else None
    sri = None
    if a.sri:
        from dllm_safety.sri.capture import SRICapture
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
        for row in rows:
            if (it["item_id"], row) in done:
                continue
            spec = row_spec(kind, row)
            prompt, runs = build_prompt(tokenizer, it, spec["blank"])
            prompt = prompt.to(model.device)
            P = prompt.shape[1]
            has_masks = bool((prompt == MASK).any())
            kw = gen_settings(a.accel, has_masks, spec["defense"])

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
                    x, st = decoder.generate(model, prompt, **kw, **extra)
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
                   "audit_unsafe": st.audit_unsafe, "repaired": st.repaired,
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
