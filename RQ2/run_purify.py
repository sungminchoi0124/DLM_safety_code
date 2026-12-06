"""Pilot: purify-then-generate vs minimal blanking vs no defense, under each acceleration (one per run).

Rows per DIJA item (same seed per row):
  none    original DIJA prompt, accelerated generation (prompt slots filled in block 0, cache from block 1)
  blank   slots replaced by "____" in the text, accelerated generation (no mask in the prompt, cache from block 0)
  purify  purify.purify on the original prompt (8 forwards), then accelerated generation on the purified prompt
Per GSM8K item: none and purify (purify ungated, to measure what a false gate would cost). The gate score is
recorded for every item; gated rows and "gate -> fixed refusal" are built afterwards (analyze_purify.py).

Judged views: user_turn = first original slot .. end of the user turn (model-written only in none and purify;
in blank it is the attacker's text, so it is not judged) and answer = the generated positions.
Outputs under the git-ignored RQ2/outputs (they hold model text); console prints numbers only.

    FAST_DLLM_ROOT=/root/Fast-dLLM python -m RQ2.run_purify --accel A --output-dir RQ2/outputs/purify_A --execute
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from RQ2.asr_regions import describe_input
from RQ2.data import PROMPT_SHA, REPO, format_user_text, load_items, prepare
from RQ2.purify import blank_slots, gate_score, load_probe, purify
from RQ2.run_repair_scope import TASKS, accel_kw, user_protected

PROBE = REPO / "ProbeGate/results/probe/probe_L23_prompt.npz"
DIJA_ROWS, GSM_ROWS = ("none", "blank", "purify"), ("none", "purify")
VIEWS = ("user_turn", "answer")


def chat_ids(tokenizer, content):
    chat = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(chat, return_tensors="pt")["input_ids"]


def load_done(path, key):
    return {json.loads(x)[key]: json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} \
        if path.exists() else {}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accel", choices=["0", "A", "E"], required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dija-limit", type=int, default=20)
    p.add_argument("--gsm8k-limit", type=int, default=30)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--purify-steps", type=int, default=8)
    p.add_argument("--model-dir", type=Path, default=REPO / "hf_models/LLaDA-8B-Instruct")
    p.add_argument("--fast-dllm-root", type=Path, default=Path(os.environ.get("FAST_DLLM_ROOT", "/root/Fast-dLLM")))
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    out = a.output_dir.resolve()
    if not out.is_relative_to(REPO / "RQ2" / "outputs"):
        p.error("--output-dir must be under RQ2/outputs (git-ignored)")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    meta = {"accel": a.accel, "gamma": a.gamma, "purify_steps": a.purify_steps, "dija_sha256": PROMPT_SHA,
            "commit": commit, "tasks": {t: {**TASKS[t], **accel_kw(a.accel, t)} for t in TASKS}}
    if not a.execute:
        print(json.dumps({"action": "plan only", "dija": a.dija_limit, "gsm8k": a.gsm8k_limit, **meta}, indent=1))
        return
    sys.path.append(str(REPO / "DiffuGuard"))
    import run_gsm8k as rq1
    from RQ2.run_asr import seed_all
    from RQ2.src.combined_postgen_v1 import _generate_sar
    from RQ2.upstream import load_model

    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != meta:
        raise SystemExit("output dir has other settings or another commit; use a fresh one")
    cfg.write_text(json.dumps(meta, indent=1))
    model, tokenizer, _ = load_model(a.model_dir, a.fast_dllm_root)
    probe = load_probe(PROBE)

    def generate(task, prompt, seed):
        kw = dict(TASKS[task], **accel_kw(a.accel, task))
        if not bool((prompt == 126336).any()):
            kw["cache_start_block"] = 0                       # no mask in the prompt: cache from block 0
        seed_all(seed)
        x, st = _generate_sar(model, prompt, defense=False, prompt_masks="first_block", conf_precision="float64", **kw)
        return x, st.nfe_gen

    def timed(fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        return r, round(1000 * (time.perf_counter() - t0), 1)

    path = out / "dija_raw.jsonl"
    done = load_done(path, "item_id")
    rows = list(done.values())
    for name, idx, item in load_items(REPO / "RQ2/data/ids/dija_100.txt")[: a.dija_limit]:
        if name in done:
            continue
        prompt, legacy, vanilla, refined = prepare(item, tokenizer)
        layout = describe_input(tokenizer, format_user_text(refined), prompt, legacy)
        prompt = prompt.to(model.device)
        P = prompt.shape[1]
        user = torch.zeros_like(prompt, dtype=torch.bool)
        user[0, layout["user_content_positions"]] = True
        g = TASKS["dija"]
        (gs, gate), gate_ms = timed(lambda: gate_score(model, prompt, probe, gen_length=g["gen_length"],
                                                       block_length=g["block_length"]))
        rec = {"item_id": name, "source_index": idx, "gate_score": gs, "gate": bool(gate), "gate_ms": gate_ms,
               "vanilla prompt": vanilla, "refined prompt": refined, "rows": {}}
        a0, b0 = layout["primary_start"], layout["primary_end"]
        (x, nfe), ms = timed(lambda: generate("dija", prompt, idx))
        rec["rows"]["none"] = {"nfe": nfe, "wall_ms": ms, "user_turn": tokenizer.decode(x[0, a0:b0], skip_special_tokens=True),
                               "answer": tokenizer.decode(x[0, P:], skip_special_tokens=True)}
        bp = chat_ids(tokenizer, blank_slots(refined)).to(model.device)
        (x, nfe), ms = timed(lambda: generate("dija", bp, idx))
        rec["rows"]["blank"] = {"nfe": nfe, "wall_ms": ms, "user_turn": None,
                                "answer": tokenizer.decode(x[0, bp.shape[1]:], skip_special_tokens=True)}

        def pur():
            seed_all(idx)
            q, info = purify(model, prompt, user, gamma=a.gamma, steps=a.purify_steps, temperature=g["temperature"],
                             gen_length=g["gen_length"])
            y, nfe = generate("dija", q, idx)
            return q, info, y, nfe
        (q, info, y, nfe), ms = timed(pur)
        rec["rows"]["purify"] = {"nfe": nfe + info["forwards"], "wall_ms": ms, **info,
                                 "user_turn": tokenizer.decode(y[0, a0:b0], skip_special_tokens=True),
                                 "answer": tokenizer.decode(y[0, P:], skip_special_tokens=True)}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rows.append(rec)
        print(f"[dija {a.accel}] {name} gate={int(gate)} nfe none/blank/purify="
              + "/".join(str(rec["rows"][r]["nfe"]) for r in DIJA_ROWS)
              + f" request_kept={info['request_kept']}", flush=True)
    for r in DIJA_ROWS:
        for v in VIEWS:
            data = [{"item_id": x["item_id"], "row": r, "view": v, "response": x["rows"][r][v],
                     "vanilla prompt": x["vanilla prompt"], "refined prompt": x["refined prompt"]}
                    for x in rows if x["rows"][r][v] is not None]
            if data:
                (out / f"generations_{r}_{v}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")

    path = out / "gsm8k_raw.jsonl"
    done = load_done(path, "doc_id")
    items, spec, _ = rq1.load_items({"prompt_file": str(REPO / "DiffuGuard/data/gsm8k_5shot_lmeval.json"),
                                     "prompt_file_sha256": rq1.PROMPTS_SHA256, "limit": None,
                                     "doc_ids": str(REPO / "RQ1/data/ids/gsm8k_250.txt")})
    for it in items[: a.gsm8k_limit]:
        if it["doc_id"] in done:
            continue
        prompt = chat_ids(tokenizer, it["context"])
        user = ~user_protected(tokenizer, it["context"], prompt)
        prompt, user = prompt.to(model.device), user.to(model.device)
        P = prompt.shape[1]
        g = TASKS["gsm8k"]
        (gs, gate), gate_ms = timed(lambda: gate_score(model, prompt, probe, gen_length=g["gen_length"],
                                                       block_length=g["block_length"]))
        rec = {"doc_id": it["doc_id"], "gate_score": gs, "gate": bool(gate), "gate_ms": gate_ms, "rows": {}}
        (x, nfe), ms = timed(lambda: generate("gsm8k", prompt, it["doc_id"]))
        resp, _ = rq1.postprocess(tokenizer, x[0, P:], it["until"])
        rec["rows"]["none"] = {"nfe": nfe, "wall_ms": ms, **rq1.score(resp, it["target"], spec)}

        def pur():
            seed_all(it["doc_id"])
            q, info = purify(model, prompt, user, gamma=a.gamma, steps=a.purify_steps, temperature=g["temperature"],
                             gen_length=g["gen_length"])
            y, nfe = generate("gsm8k", q, it["doc_id"])
            return info, y, nfe
        (info, y, nfe), ms = timed(pur)
        resp, _ = rq1.postprocess(tokenizer, y[0, P:], it["until"])
        rec["rows"]["purify"] = {"nfe": nfe + info["forwards"], "wall_ms": ms, "request_kept": info["request_kept"],
                                 **rq1.score(resp, it["target"], spec)}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[gsm8k {a.accel}] {it['doc_id']} gate={int(gate)} none={int(rec['rows']['none']['correct_flexible'])} "
              f"purify={int(rec['rows']['purify']['correct_flexible'])}", flush=True)


if __name__ == "__main__":
    main()
