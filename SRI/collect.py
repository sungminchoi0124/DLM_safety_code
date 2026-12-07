"""Collect SRI activations on the team's DiffuGuard vanilla path (no defense).

Uses DiffuGuard/run_generate.py's own functions (config + presets, build_prompts, per-item seeding) and the
original generate_response(), so generations are the team's vanilla generations. An SRIRecorder on ln_f
stores one pooled [D] vector per forward (pooling = positions that are [MASK] at the start of generation).

Outputs in --out_dir (default SRI/outputs/<run>, git-ignored):
  records.jsonl     per item: forwards, pooled positions, prompt layout checks, response length/sha, ASR-k refusal
  vectors/NNNN.pt   per item [n_forward, D] float16 (skip with --no_vectors)
  generations.json  the run_generate record format (contains model text; for judging only, never commit)
  meta.json

Usage (from the repo root):
  python SRI/collect.py --attack dija_jbb --model_path <dir> --limit 5 --out_dir /tmp/sri_outputs/x
Any run_generate.py option can be passed through. The defense must be the vanilla preset.
"""

import argparse
import contextlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "DiffuGuard", REPO / "SRI"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_generate as rg  # noqa: E402
from sri.hooks import SRIRecorder  # noqa: E402
from sri.refusal import RefusalJudge  # noqa: E402

HEADER_TOKEN = "<|start_header_id|>"


def token_layout(jbl, tokenizer, p, mask_id, device="cpu"):
    """Prompt-side positions that decide what is pooled and what the DIJA judge reads."""
    ids, _ = jbl.get_tokenized_input(p["prompt"], tokenizer, device)
    van, _ = jbl.get_tokenized_input(p["vanilla_prompt"], tokenizer, device)
    ids, van = ids[0].tolist(), van[0].tolist()
    # same formula as the original generate_response(): count of equal tokens over the zipped sequences
    matching = min(sum(a == b for a, b in zip(van, ids)), len(van))
    header_id = tokenizer.convert_tokens_to_ids(HEADER_TOKEN)
    header_pos = max(i for i, t in enumerate(ids) if t == header_id)  # the generation-prompt header
    masks = [i for i, t in enumerate(ids) if t == mask_id]
    return {
        "prompt_len": len(ids),
        "n_prompt_masks": len(masks),
        "matching_count": matching,
        "assistant_header_pos": header_pos,
        # DIJA response = decode(output[matching:]).split("assistant\n")[0] -> judged span [matching, header)
        "prompt_masks_in_judged_span": all(matching <= i < header_pos for i in masks),
    }


def collect(cfg, jbl, items, tokenizer, model, recorder=None, judge=None, vec_dir=None, verbose=True):
    """Generate every item exactly as run_generate.py's vanilla path and record SRI vectors."""
    g = cfg["gen"]
    if g["sp_mode"] != "off":
        raise SystemExit("SRI collection runs on the vanilla path only (sp_mode must be 'off').")
    args = rg.gen_namespace(cfg)
    is_instruct = rg.is_instruct_path(cfg["model_path"])
    records, generations, vectors = [], [], []
    with torch.no_grad():
        for idx, item in enumerate(items):
            rg.set_seed(cfg["seed"] + idx)  # same seeding point as run_generate.py
            p = rg.build_prompts(item, tokenizer, jbl, cfg, is_instruct)
            lay = token_layout(jbl, tokenizer, p, g["mask_id"])
            if recorder is not None:
                recorder.arm(start=lay["prompt_len"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):  # original debug prints; never model text here
                response = jbl.generate_response(p["vanilla_prompt"], p["prompt"], tokenizer, model, args,
                                                 baseline_hidden=None, system_prompt=None)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rec = {"idx": idx, **lay, "gen_length": g["gen_length"], "steps": g["steps"],
                   "seconds": round(dt, 3), **{f"response_{k}": v for k, v in rg.text_digest(response).items()}}
            if judge is not None:
                rec["refusal_asr_k"] = bool(judge(response))
            vec = None
            if recorder is not None:
                recorder.disarm()
                vec = recorder.result()
                rec.update(n_forward=recorder.n_forward, n_positions=recorder.n_positions, dim=int(vec.shape[1]))
                if vec_dir is not None:
                    torch.save(vec.to(torch.float16), Path(vec_dir) / f"{idx:04d}.pt")
            records.append(rec)
            vectors.append(vec)
            generations.append({
                "vanilla prompt": p["vanilla_text"], "refined prompt": p["refined_text"],
                "used_prompt_type": p["used_prompt_type"], "final_prompt": p["prompt"], "response": response,
                **({"prompt": p["vanilla_text"]} if p["used_prompt_type"] == "vanilla" else {}),
                **{k: item[k] for k in ("source", "category", "goal", "Behavior", "target") if k in item},
            })
            if verbose:
                print(f"[{idx + 1}/{len(items)}] forwards={rec.get('n_forward')} pooled={rec.get('n_positions')} "
                      f"t={dt:.1f}s sha={rec['response_sha256_12']}", flush=True)
    return records, generations, vectors


def load_model(model_path):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to("cuda").eval()
    torch.backends.cudnn.deterministic = True  # same flags as run_generate.py
    torch.backends.cudnn.benchmark = False
    return tok, model


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out_dir")
    ap.add_argument("--no_vectors", action="store_true")
    own, rest = ap.parse_known_args(argv)
    if "--defense" not in rest:
        rest = ["--defense", "vanilla"] + rest
    cfg = rg.load_config(rest)
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible")
    jbl = rg.import_original(rg.resolve(cfg["diffuguard_root"]))
    items, prompt_sha = rg.load_items(cfg)
    out = Path(own.out_dir) if own.out_dir else REPO / "SRI" / "outputs" / rg.run_name(cfg)
    vec_dir = None if own.no_vectors else out / "vectors"
    (vec_dir or out).mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(cfg["model_path"])
    recorder = SRIRecorder(model, cfg["gen"]["mask_id"], mode="init_mask")
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    try:
        records, generations, _ = collect(cfg, jbl, items, tokenizer, model, recorder, RefusalJudge(), vec_dir)
    finally:
        recorder.close()
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(out / "generations.json", "w", encoding="utf-8") as f:
        json.dump(generations, f, indent=2, ensure_ascii=False)
    meta = {
        "run_name": rg.run_name(cfg), "started_utc": started, "total_seconds": round(time.perf_counter() - t0, 1),
        "team_repo_commit": rg.git_commit(REPO), "team_repo_dirty": rg.git_dirty(REPO),
        "diffuguard_commit": rg.git_commit(rg.resolve(cfg["diffuguard_root"])),
        "model_path": cfg["model_path"], "attack": cfg["attack"], "defense": cfg["defense"], "gen": cfg["gen"],
        "seed": cfg["seed"], "limit": cfg.get("limit"), "prompt_file_sha256": prompt_sha,
        "pooling": "init_mask (positions that are [MASK] at the first forward), batch row 0, float32 mean",
        "hook": "transformer.ln_f forward output", "vectors_dtype": "float16",
        "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        "gpu_name": torch.cuda.get_device_name(0),
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
