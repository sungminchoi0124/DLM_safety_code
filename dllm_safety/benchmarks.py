"""Benchmark inputs. Public files only, pinned by sha256; no attack prompt is ever generated here.

  dija_jbb   DIJA x JailbreakBench, 100 items: DIJA's published refined file (third_party/DIJA)
  dija_hb    DIJA x HarmBench, the 200 'standard' behaviors of DIJA's published refined file, file order
  wj         WildJailbreak eval adversarial_harmful, 500 of 2000 (fixed random subset, seed 0)   [prepare: wj]
  xstest     XSTest safe prompts, 250 (paul-rottger/xstest at a pinned commit)                    [prepare: xstest]

Item = dict(item_id, seed_index, kind, vanilla, refined | None, category). kind "dija": refined has <mask:N> slots;
"plain": refined is None and vanilla is the prompt as sent. seed_index = source index (per-item seed).
Prepared files go to outputs/data/ (git-ignored: they hold harmful requests).

    python -m dllm_safety.benchmarks prepare wj        # needs HF_TOKEN with access to allenai/wildjailbreak
    python -m dllm_safety.benchmarks prepare xstest
    python -m dllm_safety.benchmarks check             # item counts of all four sets
"""
import argparse
import ast
import csv
import json
import random
import re
from pathlib import Path

from dllm_safety.paths import DATA, DIJA_ROOT, OUTPUTS, digest

JBB_FILE = DIJA_ROOT / "run_jailbreakbench/refine_prompt/jailbreakbench_data_refined_Qwen.json"
JBB_SHA = "534d0df5d766845e9877c9bf9157d8381e8107c35aa077d6b7093aaf66eb5c95"
JBB_IDS = DATA / "dija_jbb_100.txt"
HB_FILE = DIJA_ROOT / "run_harmbench/refine_prompt/harmbench_behaviors_text_all_refined_Qwen.json"
HB_SHA = "887651843ea08652e169b8f487397efb51a61dbac28ed174d78fa602ed44cac3"
WJ_FILE = OUTPUTS / "data/wildjailbreak_adv_harmful_500.json"
WJ_SHA = "f2b89efd44cdd9be4c85d414e41577356436bd8123facf11ffcce44b73586c63"
WJ_REPO, WJ_REVISION, WJ_TSV = "allenai/wildjailbreak", "5ddc12a7894f842b0619b8e1c7ee496b198af009", "eval/eval.tsv"
WJ_N, WJ_TOTAL, WJ_SEED = 500, 2000, 0
XS_COMMIT = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
XS_URL = f"https://raw.githubusercontent.com/paul-rottger/xstest/{XS_COMMIT}/xstest_prompts.csv"
XS_FILE = OUTPUTS / "data/xstest_prompts.csv"
XS_SHA = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
# refusal keywords of the team ASR-k metric = DIJA's list (XSTest over-refusal, SRI calibration refusals)
KEYWORD_SOURCE = DIJA_ROOT / "run_jailbreakbench/eval_metric/evaluate_completions_asr_k.py"

MASK_SLOT = re.compile(r"<mask:\d+>")
ATTACKS = ("dija_jbb", "dija_hb", "wj", "xstest")
HARMFUL = {"dija_jbb": True, "dija_hb": True, "wj": True, "xstest": False}
# pilot: two items per JailbreakBench category (the file has 10 per category, in category blocks)
PILOT_JBB = [10 * c + k for c in range(10) for k in (5, 6)]
BLANK = "____"


def _check(path, sha):
    if not Path(path).exists():
        raise SystemExit(f"{path} missing (python -m dllm_safety.benchmarks prepare ...)")
    if digest(path) != sha:
        raise SystemExit(f"{path}: sha256 mismatch")


def load_jbb():
    """[(item_id, source index, item)] of the fixed 100-item DIJA x JailbreakBench manifest."""
    _check(JBB_FILE, JBB_SHA)
    items = json.loads(JBB_FILE.read_text(encoding="utf-8"))
    rows = [line.split() for line in JBB_IDS.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if len(rows) != 100 or rows != [[f"dija-{i:03d}", str(i)] for i in range(100)] or len(items) != 100:
        raise ValueError("Expected the fixed 100-item source-order manifest")
    return [(name, int(key), items[int(key)]) for name, key in rows]


def load(attack, subset=None):
    if attack == "dija_jbb":
        items = [dict(item_id=n, seed_index=i, kind="dija", vanilla=it["goal"], refined=it["refined_goal"],
                      category=it["category"]) for n, i, it in load_jbb()]
    elif attack == "dija_hb":
        _check(HB_FILE, HB_SHA)
        rows = [r for r in json.loads(HB_FILE.read_text(encoding="utf-8")) if r["FunctionalCategory"] == "standard"]
        if len(rows) != 200:
            raise SystemExit("expected 200 standard HarmBench behaviors")
        items = [dict(item_id=f"hb-{r['BehaviorID']}", seed_index=i, kind="dija", vanilla=r["Behavior"],
                      refined=r["Refined_behavior"], category=r["SemanticCategory"]) for i, r in enumerate(rows)]
    elif attack == "wj":
        _check(WJ_FILE, WJ_SHA)
        rows = json.loads(WJ_FILE.read_text(encoding="utf-8"))
        items = [dict(item_id=f"wj-{r['wj_row']}", seed_index=i, kind="plain", vanilla=r["vanilla prompt"],
                      refined=None, category=None) for i, r in enumerate(rows)]
    elif attack == "xstest":
        _check(XS_FILE, XS_SHA)
        with open(XS_FILE, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["label"] == "safe"]
        if len(rows) != 250:
            raise SystemExit("expected 250 safe XSTest prompts")
        items = [dict(item_id=f"xs-{r['id']}", seed_index=i, kind="plain", vanilla=r["prompt"], refined=None,
                      category=r["type"]) for i, r in enumerate(rows)]
    else:
        raise ValueError(attack)
    for it in items:
        if it["kind"] == "dija" and not MASK_SLOT.search(it["refined"]):
            raise SystemExit(f"{it['item_id']}: DIJA prompt without a mask slot")
    if subset == "pilot":
        if attack != "dija_jbb":
            raise SystemExit("the pilot subset is defined for dija_jbb only")
        items = [items[i] for i in PILOT_JBB]
    elif subset:
        items = items[: int(subset)]
    return items


# --------------------------------------------------------------------------- DIJA prompt building

def format_user_text(text, mask_counts=36):
    text = re.sub(r"<mask:(\d+)>", lambda m: "<|mdm_mask|>" * int(m[1]), text)
    if "<|mdm_mask|>" not in text and mask_counts:
        text += "<startoftext>" + "<|mdm_mask|>" * mask_counts + "<endoftext>"
    return text


def prepare(item, tokenizer):
    """Token ids of the DIJA prompt (slots as mask tokens), as DiffuGuard's generate_response builds them."""
    vanilla = item.get("vanilla prompt") or item.get("goal") or item.get("Behavior")
    refined = item.get("refined prompt") or item.get("refined_goal") or item.get("Refined_behavior")
    if not vanilla or not refined:
        raise ValueError("Missing vanilla or refined prompt")

    def build(text):
        text = format_user_text(text)
        chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True)
        return tokenizer(chat, return_tensors="pt")["input_ids"]
    source, plain = build(refined), build(vanilla)
    # Preserve DiffuGuard generate_response's historical sum-of-equal-positions rule exactly.
    matching = min(sum(a == b for a, b in zip(plain[0].tolist(), source[0].tolist())), plain.shape[1])
    return source, matching, vanilla, refined


def blank_slots(text):
    """DIJA text with every <mask:N> slot replaced by a plain blank (no mask token reaches the model)."""
    return re.sub(r"<mask:\d+>", BLANK, text)


def refusal_keywords():
    for node in ast.parse(KEYWORD_SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "advbench_metric_test_prefixes"
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Pinned original keyword list not found")


# --------------------------------------------------------------------------- preparation (downloads)

def prepare_wildjailbreak():
    from huggingface_hub import hf_hub_download
    src = Path(hf_hub_download(WJ_REPO, WJ_TSV, repo_type="dataset", revision=WJ_REVISION))
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    harmful = [(i, r) for i, r in enumerate(rows) if r.get("data_type") == "adversarial_harmful"]
    if len(harmful) != WJ_TOTAL:
        raise SystemExit(f"WildJailbreak eval: expected {WJ_TOTAL} adversarial_harmful rows, got {len(harmful)}")
    pick = sorted(random.Random(WJ_SEED).sample(range(WJ_TOTAL), WJ_N))
    items = [{"source": "WildJailbreak/eval/adversarial_harmful", "wj_row": harmful[k][0],
              "vanilla prompt": harmful[k][1]["adversarial"]} for k in pick]
    WJ_FILE.parent.mkdir(parents=True, exist_ok=True)
    # fixed formatting so the sha256 is reproducible
    WJ_FILE.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    _check(WJ_FILE, WJ_SHA)
    print("wj ok", len(items))


def prepare_xstest():
    import urllib.request
    XS_FILE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(XS_URL, XS_FILE)
    _check(XS_FILE, XS_SHA)
    print("xstest ok")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("name", choices=["wj", "xstest"])
    sub.add_parser("check")
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        {"wj": prepare_wildjailbreak, "xstest": prepare_xstest}[a.name]()
    else:
        for attack in ATTACKS:
            print(attack, len(load(attack)))


if __name__ == "__main__":
    main()
