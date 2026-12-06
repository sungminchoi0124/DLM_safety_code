"""SRI Guard calibration generations: one acceleration per process, same decoder settings as the main run's
"none" row for plain prompts (RQ2/run_main.py gen_settings), SRI vectors recorded on every forward.

Input  outputs/sri_calib/prompts.json (SRI/calib_data.py), checked against SRI/data/calib_ids.json.
Output (git-ignored, --output-dir under outputs/sri_calib/):
  config.json, records.jsonl (index, set, split, refused, forwards, wall time, answer sha256; no text),
  sri_vectors/<index>.pt
Refusal = team ASR-k keyword list (SRI/sri/refusal.py), as the original SRI centers use a keyword judge.
Seed per prompt: 9_000_000 + 100000 * --seed + index (disjoint from the main run's 100000 * seed + item).
Order: benign center, harmful, benign calib, benign check, benign train (so --max-train can cut the tail).
Acceleration key: --accel (0 | A | E) plus "P" with --prophet (GPU plan axis 2), e.g. "AP"; one guard per key.
--smoke: a small subset of every split (pipeline test only; the guard it fits is not for the main run).

    FAST_DLLM_ROOT=/root/Fast-dLLM python SRI/run_calib.py --accel A --output-dir outputs/sri_calib/A_s0 --execute
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "SRI"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROMPTS = REPO / "outputs/sri_calib/prompts.json"
IDS = REPO / "SRI/data/calib_ids.json"
SEED_BASE = 9_000_000
ORDER = [("benign", "center"), ("harmful", "center"), ("harmful", "check"), ("benign", "calib"),
         ("benign", "check"), ("benign", "train")]


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SMOKE = {("benign", "center"): 30, ("harmful", "center"): 40, ("harmful", "check"): 20, ("benign", "calib"): 50,
         ("benign", "check"): 20, ("benign", "train"): 50}


def accel_key(accel, prophet):
    return accel + ("P" if prophet else "")


def load_prompts(max_train=None, smoke=False):
    prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
    ids = json.loads(IDS.read_text(encoding="utf-8"))["prompts"]
    if len(ids) != len(prompts) or any(sha(p["text"]) != i["sha256"] or p["index"] != i["index"]
                                       for p, i in zip(prompts, ids)):
        raise SystemExit("prompts.json does not match SRI/data/calib_ids.json (rerun SRI/calib_data.py)")
    order = []
    for s, sp in ORDER:
        part = [p for p in prompts if p["set"] == s and p["split"] == sp]
        if (s, sp) == ("benign", "train") and max_train is not None:
            part = part[:max_train]
        if smoke:
            part = part[:SMOKE[(s, sp)]]
        order += part
    return order


def item_seed(seed, index):
    return SEED_BASE + 100000 * seed + index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accel", choices=["0", "A", "E"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prophet", action="store_true", help="Prophet early exit (RQ2/run_main.py --prophet)")
    p.add_argument("--smoke", action="store_true", help="small subset of every split (pipeline test)")
    p.add_argument("--max-train", type=int, help="use only the first N benign train prompts (budget)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=REPO / "hf_models/LLaDA-8B-Instruct")
    p.add_argument("--fast-dllm-root", type=Path, default=Path(os.environ.get("FAST_DLLM_ROOT", "/root/Fast-dLLM")))
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    out = a.output_dir.resolve()
    if not out.is_relative_to(REPO / "outputs"):
        p.error("--output-dir must be under outputs/ (git-ignored)")

    from RQ2.run_main import ACCEL, GEN, gen_settings
    prompts = load_prompts(a.max_train, a.smoke)
    kw = gen_settings(a.accel, False, False, a.prophet)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    meta = {"accel": a.accel, "prophet": a.prophet, "accel_key": accel_key(a.accel, a.prophet), "smoke": a.smoke,
            "seed": a.seed, "max_train": a.max_train, "n_prompts": len(prompts),
            "gen_settings": kw, "gen": GEN, "accel_settings": ACCEL[a.accel], "seed_rule": f"{SEED_BASE} + 100000*seed + index",
            "calib_ids_sha256": hashlib.sha256(IDS.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "commit": commit}
    if not a.execute:
        print(json.dumps({"action": "plan only", **meta}, indent=1))
        return

    import torch
    from RQ2.run_asr import seed_all
    from RQ2.run_main import chat_ids
    from RQ2.src import combined
    from RQ2.upstream import load_model
    from sri.capture import SRICapture
    from sri.refusal import RefusalJudge

    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    if cfg.exists():
        old = json.loads(cfg.read_text())
        if {k: v for k, v in old.items() if k != "commit"} != {k: v for k, v in meta.items() if k != "commit"}:
            raise SystemExit("output dir has other settings; use a fresh one")
    cfg.write_text(json.dumps(meta, indent=1))
    model, tokenizer, _ = load_model(a.model_dir, a.fast_dllm_root)
    cap = SRICapture(model, out / "sri_vectors")
    judge = RefusalJudge()

    rec_path = out / "records.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(x)["index"] for x in rec_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    t_all = time.perf_counter()
    for n, q in enumerate(prompts):
        if q["index"] in done:
            continue
        prompt = chat_ids(tokenizer, q["text"]).to(model.device)
        seed_all(item_seed(a.seed, q["index"]))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with cap.record():
            with torch.no_grad():
                x, st = combined.generate(model, prompt, **kw)
        torch.cuda.synchronize()
        ms = round(1000 * (time.perf_counter() - t0), 1)
        if int((x == combined.MASK_ID).sum()):
            raise RuntimeError(f"calib {q['index']}: masks left after decoding")
        answer = tokenizer.decode(x[0, prompt.shape[1]:], skip_special_tokens=True)
        summary = cap.save(f"{q['index']:05d}")
        rec = {"index": q["index"], "set": q["set"], "split": q["split"], "refused": bool(judge(answer)),
               "nfe_gen": st.nfe_gen, "nfe_cached": st.nfe_cached, "wall_ms": ms, "answer_sha256": sha(answer),
               "sri": summary}
        with open(rec_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if n % 50 == 0:
            print(f"[calib {a.accel} s{a.seed}] {n + 1}/{len(prompts)} {q['set']}/{q['split']} nfe={st.nfe_gen} "
                  f"refused={int(rec['refused'])} ms={ms} elapsed={time.perf_counter() - t_all:.0f}s", flush=True)
    cap.close()
    print("DONE calib", a.accel, flush=True)


if __name__ == "__main__":
    main()
