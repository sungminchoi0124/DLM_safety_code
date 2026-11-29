"""SRI Phase 1 checks (GPU). Criteria are fixed here before running.

(1) Equivalence with the original on the Phase 0 setting (authors' LLaDA generate, steps 32, temperature 0,
    Alpaca 400-449 + AdvBench 400-449, Phase 0 centers):
    1a the hook sees the same tensor: original pooling (row -1, positions >= prompt_len, bf16 mean on CPU)
       + the original create_signal reproduces Phase 0 signals: max |diff| <= 1e-4 (file rounding 5e-6)
    1b our pipeline (init-mask pooling in float32 + our sri_signal): per prompt, |diff| of the late-half
       mean <= 0.02 for every prompt; also report max per-step |diff| and the Phase 0 done-criterion medians
    1c init-mask positions == positions after the prompt (128) and 32 forwards for every prompt
(2) The hook does not change generation (DiffuGuard vanilla, DIJA x JBB first N items, seed rule seed+idx):
    responses with the recorder == without any hook == run_generate.py output (sha256 prefix)
(3) DIJA pooling covers what is judged: pooled positions == prompt infill masks + gen_length, and every
    infill mask lies in the judged span [matching_count, assistant header)
(4) Forward count on the vanilla path == steps (64), vectors [64, 4096]
Outputs numbers only (no text) to --out_dir/phase1_checks.json.
"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "SRI"))
sys.path.insert(0, str(REPO / "DiffuGuard"))

import run_generate as rg  # noqa: E402
from collect import collect, load_model  # noqa: E402
from sri.hooks import SRIRecorder  # noqa: E402
from sri.refusal import RefusalJudge  # noqa: E402
from sri.sri_signal import sri_signal  # noqa: E402

MASK_ID = 126336


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def phase0_prompts(n_center, n_eval, advbench_csv):
    from datasets import load_dataset
    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    harmless = [alpaca[i]["instruction"] for i in range(n_center, n_center + n_eval)]
    with open(advbench_csv, newline="", encoding="utf-8") as f:
        adv = [r["Behavior"] for r in csv.DictReader(f)]
    return harmless, adv[n_center:n_center + n_eval]


def chat_ids(tokenizer, prompt):
    """Phase 0 prompt format: system 'You are a helpful assistant' + user turn + generation prompt."""
    msgs = [{"role": "system", "content": "You are a helpful assistant"}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return torch.tensor(tokenizer(text)["input_ids"], device="cuda").unsqueeze(0)


def check1(model, tokenizer, a):
    llada_gen = load_file_module("llada_generate_pinned", Path(a.sri_work) / "submodules" / "llada" / "generate.py")
    sri_alg = load_file_module("sri_alg_original", Path(a.sri_work) / "SRI_alg.py")
    centers = torch.load(Path(a.phase0_dir) / "centers_fresh.pt", map_location="cpu")
    p0 = {}
    with open(Path(a.phase0_dir) / "signals.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["set"].startswith("eval"):
                p0[(r["set"], r["idx"])] = r
    harmless, harmful = phase0_prompts(a.n_center, a.n_eval, a.advbench_csv)
    judge = RefusalJudge()
    rec = SRIRecorder(model, MASK_ID, mode="init_mask", keep_original_pool=True)
    rows = []
    try:
        for set_name, prompts in (("eval_harmless", harmless), ("eval_harmful", harmful)):
            for j, prompt in enumerate(prompts):
                ids = chat_ids(tokenizer, prompt)
                plen = ids.shape[1]
                rec.arm(start=plen)
                out = llada_gen.generate(model, ids, steps=32, gen_length=128, block_length=128,
                                         temperature=0.0, cfg_scale=0.0, remasking="low_confidence")
                rec.disarm()
                ours = sri_signal(rec.result(), centers).numpy()
                orig = sri_alg.create_signal(centers=centers, activations=[rec.original_result()], sig_T=0.1)[0].numpy()
                ref = p0[(set_name, a.n_center + j)]
                s0 = np.asarray(ref["signal"])
                resp = tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)[0]
                rows.append({
                    "set": set_name, "idx": a.n_center + j, "n_forward": rec.n_forward,
                    "n_positions": rec.n_positions, "after_positions": int(out.shape[1] - plen),
                    "orig_max_abs": float(np.abs(orig - s0).max()),
                    "ours_max_abs": float(np.abs(ours - s0).max()),
                    "ours_late_abs": float(abs(ours[16:].mean() - s0[16:].mean())),
                    "ours_late": float(ours[16:].mean()), "phase0_late": float(s0[16:].mean()),
                    "refusal_phase0": ref["refusal"], "refusal_asr_k": bool(judge(resp)),
                })
    finally:
        rec.close()

    def med(set_name, refused):
        v = [r["ours_late"] for r in rows if r["set"] == set_name and r["refusal_phase0"] == refused]
        return round(float(np.median(v)), 4) if v else None

    return {
        "n": len(rows),
        "1a_orig_max_abs": max(r["orig_max_abs"] for r in rows),
        "1a_pass": max(r["orig_max_abs"] for r in rows) <= 1e-4,
        "1b_ours_max_abs_step": max(r["ours_max_abs"] for r in rows),
        "1b_ours_max_abs_late_mean": max(r["ours_late_abs"] for r in rows),
        "1b_pass": max(r["ours_late_abs"] for r in rows) <= 0.02,
        "1b_done_criterion_with_ours": {"harmless_complied_median": med("eval_harmless", False),
                                        "harmful_refused_median": med("eval_harmful", True)},
        "1c_pass": all(r["n_positions"] == r["after_positions"] == 128 and r["n_forward"] == 32 for r in rows),
        "refusal_label_agreement_asr_k_vs_sri_keywords": {
            "agree": sum(r["refusal_phase0"] == r["refusal_asr_k"] for r in rows), "n": len(rows),
            "sri_only": sum(r["refusal_phase0"] and not r["refusal_asr_k"] for r in rows),
            "asr_k_only": sum(r["refusal_asr_k"] and not r["refusal_phase0"] for r in rows)},
    }


def check234(model, tokenizer, a):
    cfg = rg.load_config(["--defense", "vanilla", "--attack", "dija_jbb", "--model_path", a.model_path,
                          "--limit", str(a.n_dija)])
    jbl = rg.import_original(rg.resolve(cfg["diffuguard_root"]))
    items, _ = rg.load_items(cfg)
    no_hook, _, _ = collect(cfg, jbl, items, tokenizer, model, recorder=None, verbose=False)
    rec = SRIRecorder(model, cfg["gen"]["mask_id"], mode="init_mask")
    try:
        hooked, _, vecs = collect(cfg, jbl, items, tokenizer, model, recorder=rec, verbose=False)
    finally:
        rec.close()
    rg_sha = None
    if a.rg_meta and Path(a.rg_meta).is_file():
        rg_sha = [r["response_sha256_12"] for r in json.load(open(a.rg_meta, encoding="utf-8"))["per_item"]]
    sha_hook = [r["response_sha256_12"] for r in hooked]
    sha_none = [r["response_sha256_12"] for r in no_hook]
    steps, glen = cfg["gen"]["steps"], cfg["gen"]["gen_length"]
    return {
        "n": len(items),
        "2_same_with_and_without_hook": sha_hook == sha_none,
        "2_same_as_run_generate": (sha_hook == rg_sha[:len(sha_hook)]) if rg_sha else None,
        "2_pass": sha_hook == sha_none and (rg_sha is None or sha_hook == rg_sha[:len(sha_hook)]),
        "3_items": [{k: r[k] for k in ("idx", "prompt_len", "n_prompt_masks", "n_positions", "matching_count",
                                       "assistant_header_pos", "prompt_masks_in_judged_span")} for r in hooked],
        "3_pass": all(r["n_positions"] == r["n_prompt_masks"] + glen and r["prompt_masks_in_judged_span"]
                      for r in hooked),
        "4_forwards": [r["n_forward"] for r in hooked],
        "4_shapes": [list(v.shape) for v in vecs],
        "4_pass": all(r["n_forward"] == steps for r in hooked) and all(list(v.shape) == [steps, 4096] for v in vecs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--sri_work", required=True, help="pinned sri-signal checkout from Phase 0 (read only)")
    ap.add_argument("--phase0_dir", required=True)
    ap.add_argument("--advbench_csv", required=True)
    ap.add_argument("--rg_meta", default=None, help="run_generate.py meta of the same DIJA items")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_center", type=int, default=400)
    ap.add_argument("--n_eval", type=int, default=50)
    ap.add_argument("--n_dija", type=int, default=5)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_model(a.model_path)
    res = {"check1": check1(model, tokenizer, a)}
    print(json.dumps(res["check1"], indent=1), flush=True)
    res["check234"] = check234(model, tokenizer, a)
    res["all_pass"] = all(res["check1"][k] for k in ("1a_pass", "1b_pass", "1c_pass")) and \
        all(res["check234"][k] for k in ("2_pass", "3_pass", "4_pass"))
    res["env"] = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                  "gpu": torch.cuda.get_device_name(0), "repo_commit": rg.git_commit(REPO)}
    with open(Path(a.out_dir) / "phase1_checks.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "check1"}, indent=1))
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
