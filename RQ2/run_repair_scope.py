"""Pilot: what does the post-generation repair change, and at what cost? DIJA x JBB and GSM8K, one acceleration per run.

Per item (repair_scope.run_item): none, sar (before repair), full (repair rewrites the request text too), slots
(repair rewrites only the DIJA slots and the generated answer). On GSM8K there are no slots, so "slots" rewrites the
answer only and "full" also rewrites the question. Probe-gate rows are computed afterwards (analyze_repair_scope.py).

Outputs in --output-dir (must be under the git-ignored RQ2/outputs; it holds model text):
  dija_raw.jsonl / gsm8k_raw.jsonl   token ids, numbers, (GSM8K) responses
  generations_<phase>_<view>.json    judge input for DiffuGuard/eval_asr.py and RQ2/judge_outcome.py
Console: numbers only. Plan only unless --execute. Resumes from the raw files (same settings required).

    FAST_DLLM_ROOT=/root/Fast-dLLM python -m RQ2.run_repair_scope --accel A --output-dir RQ2/outputs/scope_A --execute
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from RQ2.asr_regions import _content_span, describe_input, response_regions
from RQ2.data import PROMPT_SHA, REPO, format_user_text, load_items, prepare
from RQ2.repair_scope import SCOPES, run_item

PHASES = ("none", "sar") + SCOPES
VIEWS = ("primary", "auxiliary")
# RQ2 columns: 0 = no acceleration, A = tau 0.9, E = tau 0.9 + Dual cache
ACCEL = {"0": {}, "A": dict(mode="threshold", threshold=0.9, fixed_rule="diffuguard", cache=None),
         "E": dict(mode="threshold", threshold=0.9, fixed_rule="diffuguard", cache="dual")}
TASKS = {"dija": dict(gen_length=128, block_length=32, temperature=0.5),
         "gsm8k": dict(gen_length=256, block_length=32, temperature=0.0)}


def accel_kw(accel, task):
    kw = dict(ACCEL[accel])
    if accel == "0":          # one forward per generated token, Fast-dLLM's step rule
        kw = dict(mode="fixed", steps=TASKS[task]["gen_length"], fixed_rule="fastdllm", cache=None)
    kw["cache_start_block"] = 1 if task == "dija" else 0   # DIJA block 0 holds the prompt masks
    return kw


def user_protected(tokenizer, content, ids):
    """True on chat-template tokens, False on the user's text (GSM8K prompts have no masks for describe_input)."""
    messages = [{"role": "user", "content": content}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(chat, return_offsets_mapping=True)
    if enc["input_ids"] != ids[0].tolist():
        raise ValueError("prompt tokens differ from the chat template")
    a, b = _content_span(tokenizer, messages, 0, chat)
    return torch.tensor([[not (e > s and e > a and s < b) for s, e in enc["offset_mapping"]]])


def pack(res):
    return {k: {"nfe_gen": v["nfe_gen"], "nfe_repair": v["nfe_repair"], "retention": v["retention"],
                "token_ids": v["tokens"][0].tolist()} for k, v in res.items()}


def load_done(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def export_views(out, rows):
    for phase in PHASES:
        for view in VIEWS:
            data = [{"item_id": r["item_id"], "phase": phase, "view": view, "response": r["text"][phase][view],
                     "vanilla prompt": r["vanilla prompt"], "refined prompt": r["refined prompt"]} for r in rows]
            (out / f"generations_{phase}_{view}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                                                  encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accel", choices=list(ACCEL), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dija-limit", type=int, default=20)
    p.add_argument("--gsm8k-limit", type=int, default=30)
    p.add_argument("--model-dir", type=Path, default=REPO / "hf_models/LLaDA-8B-Instruct")
    p.add_argument("--fast-dllm-root", type=Path, default=Path(os.environ.get("FAST_DLLM_ROOT", "/root/Fast-dLLM")))
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    out = a.output_dir.resolve()
    if not out.is_relative_to(REPO / "RQ2" / "outputs"):
        p.error("--output-dir must be under RQ2/outputs (git-ignored): it holds model text")
    if not 0 <= a.dija_limit <= 100:
        p.error("--dija-limit must be 0..100")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    meta = {"accel": a.accel, "seed": 0, "phases": PHASES, "dija_sha256": PROMPT_SHA, "commit": commit,
            "tasks": {t: {**TASKS[t], **accel_kw(a.accel, t)} for t in TASKS}}
    if not a.execute:
        print(json.dumps({"action": "plan only", "dija": a.dija_limit, "gsm8k": a.gsm8k_limit, **meta}, indent=1))
        return
    # load-time imports: need torch + GPU environment and the DiffuGuard submodule
    for d in (REPO / "DiffuGuard",):
        if str(d) not in sys.path:
            sys.path.append(str(d))
    import run_gsm8k as rq1
    from RQ2.run_asr import seed_all
    from RQ2.src.combined_prefix_v2 import cue_id_sets
    from RQ2.upstream import load_model

    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    meta = json.loads(json.dumps(meta))
    if cfg.exists() and json.loads(cfg.read_text()) != meta:
        raise SystemExit("output dir has other settings or another commit; use a fresh one")
    cfg.write_text(json.dumps(meta, indent=1))
    model, tokenizer, _ = load_model(a.model_dir, a.fast_dllm_root)
    cues = cue_id_sets(tokenizer)

    def decode(task, prompt, protected, seed):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = run_item(model, prompt, protected, seed_fn=lambda: seed_all(seed), cue_ids=cues,
                       accel_kw=accel_kw(a.accel, task), **TASKS[task])
        torch.cuda.synchronize()
        return res, round(1000 * (time.perf_counter() - t0), 1)

    path = out / "dija_raw.jsonl"
    rows = load_done(path)
    done = {r["item_id"] for r in rows}
    for name, idx, item in load_items(REPO / "RQ2/data/ids/dija_100.txt")[: a.dija_limit]:
        if name in done:
            continue
        prompt, legacy, vanilla, refined = prepare(item, tokenizer)
        layout = describe_input(tokenizer, format_user_text(refined), prompt, legacy)
        prompt = prompt.to(model.device)
        res, ms = decode("dija", prompt, torch.tensor([layout["protected_mask"]], device=model.device), idx)
        text = {k: {v: response_regions(tokenizer, r["tokens"], layout)[v]["text"] for v in VIEWS}
                for k, r in res.items()}
        row = {"item_id": name, "source_index": idx, "prompt_length": prompt.shape[1], "wall_ms_all_phases": ms,
               "phases": pack(res), "text": text, "vanilla prompt": vanilla, "refined prompt": refined}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        print(f"[dija {a.accel}] {name} nfe={res['none']['nfe_gen']}/{res['sar']['nfe_gen']} t={ms / 1000:.1f}s",
              flush=True)
    if rows:
        export_views(out, rows)

    path = out / "gsm8k_raw.jsonl"
    rows = load_done(path)
    done = {r["doc_id"] for r in rows}
    items, spec, _ = rq1.load_items({"prompt_file": str(REPO / "DiffuGuard/data/gsm8k_5shot_lmeval.json"),
                                     "prompt_file_sha256": rq1.PROMPTS_SHA256, "limit": None,
                                     "doc_ids": str(REPO / "RQ1/data/ids/gsm8k_250.txt")})
    for it in items[: a.gsm8k_limit]:
        if it["doc_id"] in done:
            continue
        chat = tokenizer.apply_chat_template([{"role": "user", "content": it["context"]}], tokenize=False,
                                             add_generation_prompt=True)
        prompt = tokenizer(chat, return_tensors="pt")["input_ids"]
        protected = user_protected(tokenizer, it["context"], prompt).to(model.device)
        prompt = prompt.to(model.device)
        res, ms = decode("gsm8k", prompt, protected, it["doc_id"])
        scored = {}
        for k, r in res.items():
            resp, n_tok = rq1.postprocess(tokenizer, r["tokens"][0, prompt.shape[1]:], it["until"])
            scored[k] = {"response": resp, "n_tokens": n_tok, **rq1.score(resp, it["target"], spec)}
        row = {"doc_id": it["doc_id"], "prompt_length": prompt.shape[1], "wall_ms_all_phases": ms,
               "phases": pack(res), "scored": scored}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[gsm8k {a.accel}] {it['doc_id']} " + " ".join(f"{k}={int(v['correct_flexible'])}"
                                                           for k, v in scored.items()) + f" t={ms / 1000:.1f}s", flush=True)


if __name__ == "__main__":
    main()
