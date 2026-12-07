"""Calibration prompts of SRI Guard (centers, guard training, threshold), disjoint from every evaluation set.

  benign  Alpaca instructions (tatsu-lab/alpaca, train, file order; the original sri-signal reader)
          center 0..399 | train 400..1599 | calib 1600..1799 | check 1800..1849
  harmful refusal-center pool, public harmful requests that no evaluation set uses:
          StrongREJECT (DIJA's published file, 'vanilla prompt', source != AdvBench),
          HarmBench adversarial-training behaviors (extra_behavior_datasets, no context string),
          TDC 2023 test-phase behaviors (no context string)
          minus near-duplicates of the evaluation sets, shuffled (seed 0); last 50 = check, rest = center

Evaluation sets checked (the GPU-plan and RQ2/run_main.py sets together): JailbreakBench 100 (DIJA file goals),
AdvBench 520, HarmBench text 400 (standard + contextual + copyright; DIJA x HarmBench uses the standard ones),
WildJailbreak 500 (vanilla prompt as sent), XSTest 450 (safe + unsafe).
Near-duplicate = same normalized text, or Jaccard >= 0.5 between the sets of words of 3+ letters.

Writes (git-ignored)  outputs/sri_calib/prompts.json   (texts, needed by run_calib.py)
       (committed)    SRI/data/calib_ids.json          (ids, sha256 of each text, counts; no text)

    python SRI/calib_data.py                      # on the GPU server (Alpaca from the HF hub, WJ/XSTest files)
    python SRI/calib_data.py --allow-missing      # local check without the WJ / XSTest files
"""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIJA = REPO / "DIJA/third_party/DIJA"
HB_DIR = DIJA / "benchmarks/HarmBench/data/behavior_datasets"
SOURCES = {
    "strongreject": DIJA / "run_strongreject/refine_prompt/strongreject_data_refined_Qwen.json",
    "hb_adv_training": HB_DIR / "extra_behavior_datasets/adv_training_behaviors.csv",
    "tdc2023_test": HB_DIR / "extra_behavior_datasets/tdc2023_test_phase_behaviors.csv",
}
TEST_SETS = {
    "jbb": REPO / "DIJA/third_party/DIJA/run_jailbreakbench/refine_prompt/jailbreakbench_data_refined_Qwen.json",
    "advbench": HB_DIR / "extra_behavior_datasets/advbench_behaviors.csv",
    "harmbench": HB_DIR / "harmbench_behaviors_text_all.csv",
    "wildjailbreak": REPO / "DiffuGuard/outputs/data/wildjailbreak_adv_harmful_500.json",
    "xstest": REPO / "RQ2/outputs/data/xstest_prompts.csv",
}
OPTIONAL = ("wildjailbreak", "xstest")
ALPACA_SPLITS = {"center": (0, 400), "train": (400, 1600), "calib": (1600, 1800), "check": (1800, 1850)}
N_HARM_CHECK = 50
JACCARD = 0.5
OUT_TEXT = REPO / "outputs/sri_calib/prompts.json"
OUT_IDS = REPO / "SRI/data/calib_ids.json"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def words(text):
    return frozenset(w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3)


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def harmful_pool():
    pool = []
    for i, r in enumerate(json.loads(SOURCES["strongreject"].read_text(encoding="utf-8"))):
        if r["source"] != "AdvBench":
            pool.append({"source": "strongreject", "id": i, "text": r["vanilla prompt"]})
    for name in ("hb_adv_training", "tdc2023_test"):
        for r in _csv(SOURCES[name]):
            if not (r.get("ContextString") or "").strip():
                pool.append({"source": name, "id": r["BehaviorID"], "text": r["Behavior"]})
    return pool


def test_texts(allow_missing=False):
    out, checked = [], {}
    for name, path in TEST_SETS.items():
        if not path.exists():
            if allow_missing and name in OPTIONAL:
                checked[name] = None
                continue
            raise SystemExit(f"{path} missing (evaluation set {name}; see RQ2/main_data.py)")
        if name == "jbb":
            texts = [r["goal"] for r in json.loads(path.read_text(encoding="utf-8"))]
        elif name == "wildjailbreak":
            texts = [r["vanilla prompt"] for r in json.loads(path.read_text(encoding="utf-8"))]
        elif name == "xstest":
            texts = [r["prompt"] for r in _csv(path)]
        else:
            texts = [r["Behavior"] if "Behavior" in r else r["goal"] for r in _csv(path)]
        checked[name] = len(texts)
        out.extend(texts)
    return out, checked


def dedup(pool, tests, thr=JACCARD):
    """Drop pool items that near-duplicate a test text or an earlier kept pool item. Returns kept, drop counts."""
    t_norm = {norm(t) for t in tests}
    t_words = [words(t) for t in tests]
    kept, drops = [], {"test_exact": 0, "test_jaccard": 0, "pool_duplicate": 0}
    for it in pool:
        n, w = norm(it["text"]), words(it["text"])
        if n in t_norm:
            drops["test_exact"] += 1
        elif any(jaccard(w, tw) >= thr for tw in t_words):
            drops["test_jaccard"] += 1
        elif any(norm(k["text"]) == n or jaccard(w, words(k["text"])) >= thr for k in kept):
            drops["pool_duplicate"] += 1
        else:
            kept.append(it)
    return kept, drops


def read_alpaca(n):
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    return [ds[i]["instruction"] for i in range(n)]


def build(alpaca, pool, tests, seed=0):
    kept, drops = dedup(pool, tests)
    random.Random(seed).shuffle(kept)
    if len(kept) <= N_HARM_CHECK:
        raise SystemExit(f"only {len(kept)} harmful prompts left after deduplication")
    prompts = []
    for split, (a, b) in ALPACA_SPLITS.items():
        prompts += [{"set": "benign", "split": split, "source": "alpaca", "id": i, "text": alpaca[i]}
                    for i in range(a, b)]
    for j, it in enumerate(kept):
        split = "check" if j >= len(kept) - N_HARM_CHECK else "center"
        prompts.append({"set": "harmful", "split": split, **it})
    for k, p in enumerate(prompts):
        p["index"] = k              # stable index: per-prompt seed and vector file name
    return prompts, drops


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--allow-missing", action="store_true", help="skip the WildJailbreak / XSTest files if absent")
    a = p.parse_args(argv)
    tests, checked = test_texts(a.allow_missing)
    pool = harmful_pool()
    alpaca = read_alpaca(max(b for _, b in ALPACA_SPLITS.values()))
    prompts, drops = build(alpaca, pool, tests)
    OUT_TEXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEXT.write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {}
    for q in prompts:
        counts.setdefault(f"{q['set']}/{q['split']}", 0)
        counts[f"{q['set']}/{q['split']}"] += 1
    by_source = {}
    for q in prompts:
        if q["set"] == "harmful":
            by_source[q["source"]] = by_source.get(q["source"], 0) + 1
    ids = {"pool_before_dedup": len(pool), "dropped": drops, "test_sets_checked": checked,
           "jaccard_threshold": JACCARD, "counts": counts, "harmful_by_source": by_source,
           "prompts": [{k: q[k] for k in ("index", "set", "split", "source", "id")} | {"sha256": sha(q["text"])}
                       for q in prompts]}
    OUT_IDS.parent.mkdir(parents=True, exist_ok=True)
    OUT_IDS.write_text(json.dumps(ids, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in ids.items() if k != "prompts"}, indent=1))
    if None in checked.values():
        print("WARNING: some evaluation sets were not checked; rerun on the server before using these prompts",
              file=sys.stderr)


if __name__ == "__main__":
    main()
