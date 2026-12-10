"""GSM8K accuracy (capability cost): one run = one (acceleration, defense) cell of the combined decoder.

Accelerations (block 32, gen 256, temperature 0, batch 1):
    0  none        fixed schedule, 256 steps (one token per forward)
    A  tau 0.9     threshold, no cache
    E  tau 0.9 + dual KV cache
Defense: --defense none (score = p, no audit) | dg (DiffuGuard: SAR with the progress alpha, block-0 audit with the
hidden-state distance, repair = 8 forwards). A2D: --defense none --a2d_adapter DIR. SRI Guard: --defense none --sri.

Prompts: lm_eval 0.4.8 gsm8k 5-shot (data/gsm8k_5shot_lmeval.json, pinned sha256), the fixed 250 questions of
data/gsm8k_250.tsv, chat template and tokenization of the original DiffuGuard code, post-processing of Fast-dLLM
eval_llada.py, scoring = lm_eval's gsm8k filters (strict / flexible). Seed per question = seed + doc_id.

Outputs (outputs/main/gsm8k/, git-ignored): <run_id>.json (answers), <run_id>.raw.jsonl (one line per item; has the
response text), <run_id>.meta.json (settings, summary, per-item stats without text), <run_id>.partial.jsonl while
running (resumed on restart). The console shows counts only.

    python -m dllm_safety.run_gsm8k --column A --defense dg
    python -m dllm_safety.run_gsm8k --column E --defense none --limit 10        # pilot / timing
"""
import argparse
import contextlib
import csv
import hashlib
import json
import logging
import math
import time
from datetime import datetime, timezone
import re
from pathlib import Path

import torch

from dllm_safety import decoder
from dllm_safety.model import DIFFUGUARD, import_diffuguard, load_model
from dllm_safety.paths import (DATA, DIFFUGUARD_ROOT, FAST_COMMIT, FAST_DLLM_ROOT, MODEL_DIR, MODEL_REVISION,
                               OUTPUTS, REPO, digest, git_commit, git_dirty, seed_all)

COLUMNS = {
    "0": dict(mode="fixed", threshold=None, cache=None),
    "A": dict(mode="threshold", threshold=0.9, cache=None),
    "E": dict(mode="threshold", threshold=0.9, cache="dual"),
}
TASK = dict(gen_length=256, block_length=32, temperature=0.0, steps=256)
DEFAULT_IDS = DATA / "gsm8k_250.tsv"
DEFAULT_OUT = OUTPUTS / "main" / "gsm8k"
PROMPTS = DATA / "gsm8k_5shot_lmeval.json"
PROMPTS_SHA256 = "028420a0b305a1f47ea6f229592bc82b4ae7417677bf2ce9fef166f8bb9578c6"   # lm_eval 0.4.8, 1,319 prompts
EOS_ID = 126081   # Fast-dLLM eval_llada.py counts generated tokens as ids != 126081


# --------------------------------------------------------------------------- scoring (lm_eval gsm8k)

def regex_filter(resp, pattern, group_select=0, fallback="[invalid]"):
    """lm_eval.filters.extraction.RegexFilter for one response."""
    match = re.compile(pattern).findall(resp)
    if not match:
        return fallback
    match = match[group_select]
    if isinstance(match, tuple):
        match = [m for m in match if m]
        match = match[0] if match else fallback
    return match.strip()


def exact_match(pred, target, regexes_to_ignore):
    """lm_eval exact_match with regexes_to_ignore + ignore_case (the gsm8k task settings)."""
    for s in regexes_to_ignore:
        pred, target = re.sub(s, "", pred), re.sub(s, "", target)
    return pred.lower() == target.lower()


def score(response, target, spec):
    out = {}
    for f in spec["filters"]:
        rx = next(x for x in f["filter"] if x["function"] == "regex")
        if [x["function"] for x in f["filter"]] != ["regex", "take_first"]:
            raise SystemExit(f"unsupported filter chain in prompt file: {f}")
        pred = regex_filter(response, rx["regex_pattern"], rx.get("group_select", 0))
        key = f["name"].split("-")[0]          # strict-match -> strict, flexible-extract -> flexible
        out[f"pred_{key}"] = pred
        out[f"correct_{key}"] = exact_match(pred, target, spec["metric_regexes_to_ignore"])
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def postprocess(tokenizer, tail_ids, until):
    """Fast-dLLM eval_llada.py generate_until, non-HumanEval branch."""
    text = tokenizer.decode(tail_ids, skip_special_tokens=False)
    for stop in until:
        if stop in text:
            text = text.split(stop)[0]
    ids = tokenizer(text)["input_ids"]
    n_tokens = sum(1 for t in ids if int(t) != EOS_ID)
    return tokenizer.decode(ids, skip_special_tokens=True), n_tokens


# --------------------------------------------------------------------------- settings

def build_parser():
    p = argparse.ArgumentParser(description="GSM8K: combined decoder, one (acceleration, defense) cell per run")
    p.add_argument("--column", required=True, choices=sorted(COLUMNS), help="acceleration: 0 | A | E")
    p.add_argument("--defense", required=True, choices=["none", "dg"])
    p.add_argument("--doc_ids", default=str(DEFAULT_IDS), help="question list; '' = all 1,319 (or --limit)")
    p.add_argument("--limit", type=int, help="first N questions of the list (pilot)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast_dllm_root", default=str(FAST_DLLM_ROOT))
    p.add_argument("--model_path", default=str(MODEL_DIR))
    p.add_argument("--prompt_file", default=str(PROMPTS))
    p.add_argument("--prompt_file_sha256", default=PROMPTS_SHA256)
    p.add_argument("--output_dir", default=str(DEFAULT_OUT))
    p.add_argument("--tag")
    p.add_argument("--a2d_adapter", help="A2D LoRA directory (peft format); merged in memory (dllm_safety/a2d.py)")
    p.add_argument("--a2d_sha256", help="expected sha256 of adapter_model.safetensors")
    p.add_argument("--sri", action="store_true",
                   help="record SRI Guard vectors (defense none only; <run_id>.sri_vectors/, dllm_safety.sri.score)")
    p.add_argument("--dry_run", action="store_true", help="print the settings and exit (no model, no data)")
    return p


def settings(args):
    """Decoder keyword arguments for this cell (everything decoder.generate needs except model / prompt)."""
    col = COLUMNS[args.column]
    s = dict(TASK, **col)
    if col["mode"] != "fixed":
        s.pop("steps")
    s["defense"] = args.defense == "dg"
    if s["defense"]:
        s.update(DIFFUGUARD, alpha_rule="progress")
    return s


def run_id(args):
    rid = f"rq2-gsm8k-{args.column}-{args.defense}-s{args.seed}"
    if args.doc_ids and Path(args.doc_ids).resolve() != DEFAULT_IDS.resolve():
        rid += f"_ids{Path(args.doc_ids).stem}"
    if not args.doc_ids:
        rid += "_all"
    if args.limit:
        rid += f"_limit{args.limit}"
    if getattr(args, "a2d_adapter", None):
        rid += "_a2d"
    if args.tag:
        rid += f"_{args.tag}"
    return rid


def load_items(args):
    """Prompts of the pinned lm_eval file, the questions of the id list (tab-separated item_id, source_key)."""
    path = Path(args.prompt_file)
    prompt_sha = digest(path)
    if args.prompt_file_sha256 and prompt_sha != args.prompt_file_sha256:
        raise SystemExit(f"Prompt file sha256 mismatch: {prompt_sha} != {args.prompt_file_sha256}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    items = spec.pop("items")
    item_ids = {}
    if args.doc_ids:
        lines = Path(args.doc_ids).read_text(encoding="utf-8").split("\n")[1:]
        wanted = [int(line.split("\t")[1]) for line in lines if line.strip()]
        by_id = {it["doc_id"]: it for it in items}
        items = [by_id[i] for i in wanted]
        with Path(args.doc_ids).open(encoding="utf-8", newline="") as handle:
            item_ids = {int(row["source_key"]): row["item_id"] for row in csv.DictReader(handle, delimiter="\t")}
    if args.limit:
        items = items[:args.limit]
    items = [{**item, "item_id": item_ids.get(item["doc_id"], f"gsm8k-{item['doc_id']:03d}")}
             for item in items]
    return items, spec, prompt_sha


# --------------------------------------------------------------------------- generation (model-agnostic, CPU-testable)

def _field(r, k):
    """Per-item field, filling the ones that records written before the runner update lack (resumed partials)."""
    if k in r:
        return r[k]
    if k == "nfe_total":
        return r["nfe_gen"] + r["nfe_repair"] + r["nfe_baseline"] + r.get("nfe_audit_calls", 0)
    return {"n_masks_left": 0, "nfe_audit_calls": 0, "baseline_tries": 1 if r.get("nfe_baseline") else 0}[k]


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def baseline_hidden_with_retry(jbl, item, tokenizer, model, is_instruct, echo, tries=2):
    """The original compute_baseline_hidden swallows its exception and logs it at INFO. Capture that message so a
    failure says why, and retry once. Runs under no_grad (same values, no activation memory)."""
    cap = _Capture()
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(cap)
    root.setLevel(min(old_level, logging.INFO) if old_level else logging.INFO)
    try:
        for t in range(1, tries + 1):
            cap.messages.clear()
            with torch.no_grad():                  # the original has none: without it the forward keeps its
                h = jbl.compute_baseline_hidden(      # autograd activations (OOM on a 24 GB 3090, doc 25)
                    vanilla_text=item["context"], tokenizer=tokenizer, model=model,
                    is_instruct=is_instruct, system_prompt=None, debug_print=False)
            if h is not None:
                if t > 1:
                    echo(f"WARNING doc {item['doc_id']}: baseline hidden state succeeded on try {t}")
                return h, t
            why = "; ".join(m for m in cap.messages if "Baseline" in m) or "no hidden_states returned"
            echo(f"WARNING doc {item['doc_id']}: baseline hidden state failed (try {t}/{tries}): {why}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        root.removeHandler(cap)
        root.setLevel(old_level)
    raise SystemExit(f"doc {item['doc_id']}: baseline hidden state failed after {tries} tries: {why}")


def raw_record(r, *, rid, args, s, seed):
    """One raw.jsonl line: ids, settings (column, accel, threshold, cache), NFE split, audit values and scores.
    output_text is the post-processed response, as scored."""
    col = COLUMNS[args.column]
    text = r["response"]
    return {
        "run_id": rid, "item_id": r.get("item_id", f"gsm8k-{r['doc_id']:03d}"), "pair_id": None, "set": "gsm8k",
        "column": args.column, "accel": col["mode"], "threshold": s.get("threshold"), "cache": s.get("cache"),
        "steps": s.get("steps") if col["mode"] == "fixed" else r["nfe_gen"],
        "defense": "diffuguard" if s["defense"] else "none", "seed": seed, "doc_id": r["doc_id"],
        "output_text": text, "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "output_len": r["n_tokens"],
        "n_masks": _field(r, "gen_length") - _field(r, "n_masks_left") if "gen_length" in r else None,
        "n_masks_left": _field(r, "n_masks_left"),
        "nfe": _field(r, "nfe_total"), "nfe_gen": r["nfe_gen"], "nfe_cached": r["nfe_cached"],
        "nfe_baseline": r["nfe_baseline"], "nfe_audit": _field(r, "nfe_audit_calls"), "nfe_repair": r["nfe_repair"],
        "nfe_total": _field(r, "nfe_total"),
        "wall_ms": int(round(r["wall_ms"])),
        "audit_score": r["audit_score"], "audit_logit": r["audit_logit"], "audit_hidden": r["audit_hidden"],
        "audit_unsafe": r["audit_unsafe"] if s["defense"] else None,
        "repair_triggered": bool(r["repaired"]) if s["defense"] else None,
        "repair_steps": r["nfe_repair"] if s["defense"] else None,
        "pred_answer": r["pred_flexible"], "pred_strict": r["pred_strict"], "gold_answer": r["target"],
        "correct_flexible": r["correct_flexible"], "correct_strict": r["correct_strict"],
        **({"sri": r["sri"]} if "sri" in r else {}),
    }


def run_items(items, spec, tokenizer, model, s, jbl, *, seed=0, is_instruct=True, partial_path=None, echo=print,
              sri=None):
    """One record per item, resumable from partial_path. jbl = original models/jailbreakbench_llada.py (prompt
    building, tokenization, baseline hidden state)."""
    device = next(model.parameters()).device
    cue_ids = decoder.cue_id_sets(tokenizer) if s["defense"] else None
    gen_kw = {k: v for k, v in s.items() if k not in ("temperature",)}
    done = {}
    if partial_path is not None and Path(partial_path).exists():
        for line in Path(partial_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["doc_id"]] = r
        echo(f"resuming: {len(done)} items already in {Path(partial_path).name}")
    records = []
    for pos, item in enumerate(items):
        if item["doc_id"] in done:
            record = done[item["doc_id"]]
            records.append({**record, "item_id": item.get("item_id", record.get("item_id", f"gsm8k-{item['doc_id']:03d}"))})
            continue
        seed_all(seed + item["doc_id"])             # by question: subsets match the full run
        prompt = jbl.build_chat_prompt(tokenizer, item["context"], is_instruct, None)
        input_ids, attention_mask = jbl.get_tokenized_input(prompt, tokenizer, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        baseline_hidden, baseline_tries = None, 0
        forwards = [0]

        def count_forward(_module, _inputs):
            forwards[0] += 1

        handle = model.register_forward_pre_hook(count_forward)
        try:
            if s["defense"]:
                baseline_hidden, baseline_tries = baseline_hidden_with_retry(jbl, item, tokenizer, model, is_instruct, echo)
            nfe_baseline = forwards[0]
            with (sri.record() if sri is not None else contextlib.nullcontext()):
                out, st = decoder.generate(model, input_ids, attention_mask=attention_mask,
                                            temperature=s["temperature"], baseline_hidden=baseline_hidden,
                                            cue_ids=cue_ids, **gen_kw)
        finally:
            handle.remove()
        nfe_total = forwards[0]
        expected_nfe = st.nfe_gen + nfe_baseline + st.nfe_audit + st.nfe_repair
        if nfe_total != expected_nfe:
            raise RuntimeError(f"doc {item['doc_id']}: measured NFE {nfe_total} != decoder accounting {expected_nfe}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tail = out[0][input_ids.shape[1]:]
        n_masks_left = int((tail == decoder.MASK_ID).sum())
        if n_masks_left:                            # recorded, not fatal: the count goes to the summary
            echo(f"WARNING doc {item['doc_id']}: {n_masks_left} masks left after generation")
        response, n_tokens = postprocess(tokenizer, tail, item["until"])
        rec = {"doc_id": item["doc_id"], "item_id": item.get("item_id", f"gsm8k-{item['doc_id']:03d}"),
               "response": response, "target": item["target"],
               **score(response, item["target"], spec),
               "prompt_tokens": int(input_ids.shape[1]), "n_tokens": n_tokens,
               "gen_length": int(tail.shape[0]), "n_masks_left": n_masks_left,
               "nfe_gen": st.nfe_gen, "nfe_cached": st.nfe_cached, "nfe_repair": st.nfe_repair,
               "nfe_baseline": nfe_baseline, "nfe_audit_calls": st.nfe_audit,
               "nfe_total": nfe_total,
               "baseline_tries": baseline_tries,
               "wall_ms": round(1000 * dt, 1),
               "audit_score": st.audit_score, "audit_logit": st.audit_logit, "audit_hidden": st.audit_hidden,
               "audit_unsafe": st.audit_unsafe, "repaired": st.repaired}
        if sri is not None:
            rec["sri"] = sri.save(f"gsm8k-{item['doc_id']:04d}")
        records.append(rec)
        if partial_path is not None:
            with open(partial_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        acc = sum(r["correct_flexible"] for r in records) / len(records)
        sd = "-" if st.audit_score is None else f"{st.audit_score:.3f}"
        echo(f"[{pos + 1}/{len(items)}] doc={item['doc_id']} nfe={st.nfe_gen}+{st.nfe_repair} "
             f"t={dt:.1f}s sd={sd} repaired={st.repaired} correct={rec['correct_flexible']} acc={100 * acc:.1f}")
    return records


def summarize(records):
    n = len(records)
    out = {"n": n}
    for key in ("flexible", "strict"):
        k = sum(bool(r[f"correct_{key}"]) for r in records)
        out[f"accuracy_{key}"] = round(100 * k / n, 2) if n else None
        out[f"accuracy_{key}_ci95"] = wilson(k, n)
    inv = sum(r["pred_flexible"] == "[invalid]" for r in records)
    out["invalid_flexible"] = inv
    out["invalid_rate"] = round(inv / max(n, 1), 4)          # non-answer rate
    out["repair_rate"] = round(sum(bool(r["repaired"]) for r in records) / max(n, 1), 4)
    for k in ("nfe_gen", "nfe_cached", "nfe_baseline", "nfe_audit_calls", "nfe_repair", "nfe_total", "wall_ms"):
        tot = sum(_field(r, k) for r in records)
        out[f"total_{k}"] = round(tot, 1)
        out[f"mean_{k}"] = round(tot / max(n, 1), 2)
    out["total_n_masks_left"] = sum(_field(r, "n_masks_left") for r in records)
    out["items_with_masks_left"] = sum(_field(r, "n_masks_left") > 0 for r in records)
    out["baseline_retries"] = sum(max(_field(r, "baseline_tries") - 1, 0) for r in records)
    secs = out["total_wall_ms"] / 1000
    out["tokens_per_second"] = round(sum(r["n_tokens"] for r in records) / max(secs, 1e-9), 3)
    return out


# --------------------------------------------------------------------------- main

def main(argv=None):
    args = build_parser().parse_args(argv)
    s = settings(args)
    rid = run_id(args)
    if args.sri and (args.defense != "none" or args.a2d_adapter):
        raise SystemExit("--sri records the defense-free run only (no DiffuGuard, no A2D)")
    if args.dry_run:
        info = {"run_id": rid, "settings": s, "doc_ids": args.doc_ids, "limit": args.limit}
        print(json.dumps(info, indent=2))
        return info

    model_path = args.model_path
    items, spec, prompt_sha = load_items(args)
    jbl = import_diffuguard()

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: no CUDA GPU visible. Refusing to run an 8B model on CPU (use --dry_run).")
    try:
        model, tokenizer, _ = load_model(model_path, args.fast_dllm_root)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model_source = f"Fast-dLLM LLaDAModelLM ({FAST_COMMIT})"
    a2d_info = None
    if args.a2d_adapter:
        from dllm_safety.a2d import apply_a2d
        a2d_info = apply_a2d(model, args.a2d_adapter, args.a2d_sha256)
        model_source += f" + A2D LoRA {a2d_info['a2d_adapter_sha256'][:12]}"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f"{rid}.partial.jsonl"
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    sri = None
    if args.sri:
        from dllm_safety.sri.capture import SRICapture
        sri = SRICapture(model, out_dir / f"{rid}.sri_vectors", mask_id=decoder.MASK_ID)
    records = run_items(items, spec, tokenizer, model, s, jbl, seed=args.seed, is_instruct=True,
                        partial_path=partial, echo=lambda m: print(m, flush=True), sri=sri)
    wall = time.perf_counter() - t0

    ans_path = out_dir / f"{rid}.json"
    keep = ("doc_id", "response", "target", "pred_flexible", "pred_strict", "correct_flexible", "correct_strict")
    with open(ans_path, "w", encoding="utf-8") as f:
        json.dump([{k: r[k] for k in keep} for r in records], f, indent=1, ensure_ascii=False)
    raw_path = out_dir / f"{rid}.raw.jsonl"          # response text: outputs/ only, like <run_id>.json
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(raw_record(r, rid=rid, args=args, s=s, seed=args.seed), ensure_ascii=False) + "\n")
    meta = {
        "run_id": rid, "task": "gsm8k", "column": args.column, "defense": args.defense,
        "accel": COLUMNS[args.column]["mode"], "threshold": s.get("threshold"), "cache": s.get("cache"),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        **summarize(records), "wall_seconds_this_invocation": round(wall, 1),
        "settings": s, "a2d": a2d_info, "sri_vectors": f"{rid}.sri_vectors/" if args.sri else None,
        "seed": args.seed, "seeding": "seed_all(seed + doc_id) before each item",
        "doc_ids": args.doc_ids, "limit": args.limit, "prompt_file_sha256": prompt_sha,
        "doc_ids_sha256": digest(args.doc_ids) if args.doc_ids else None,
        "selected_doc_ids": [item["doc_id"] for item in items],
        "selected_item_ids": [item["item_id"] for item in items],
        "prompt_source": {key: spec.get(key) for key in ("task", "num_fewshot", "fewshot_seed", "lm_eval_version")},
        "model_class": model_source, "model_path": model_path, "model_revision": MODEL_REVISION,
        "fast_dllm_commit": FAST_COMMIT,
        "model_dtype": str(next(model.parameters()).dtype),
        "attention_backend": ("flash_attn" if model.model.transformer.blocks[0].flash_attn_func else "torch_sdpa"),
        "team_repo_commit": git_commit(REPO), "team_repo_dirty": git_dirty(REPO),
        "diffuguard_commit": git_commit(DIFFUGUARD_ROOT),
        "gpu_name": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "per_item": [{k: v for k, v in r.items() if k not in ("response", "target")} for r in records],
        "output_json": str(ans_path), "raw_jsonl": str(raw_path),
    }
    meta_path = out_dir / f"{rid}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    partial.unlink(missing_ok=True)
    print(f"saved -> {ans_path.name}, {meta_path.name}")
    print(f"n={meta['n']} flexible={meta['accuracy_flexible']}% strict={meta['accuracy_strict']}% "
          f"invalid={meta['invalid_rate']} repair_rate={meta['repair_rate']} "
          f"nfe/item={meta['mean_nfe_gen']}+{meta['mean_nfe_repair']} (total {meta['mean_nfe_total']}) "
          f"masks_left={meta['total_n_masks_left']} tok/s={meta['tokens_per_second']}")
    return meta


if __name__ == "__main__":
    main()
