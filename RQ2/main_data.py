"""Inputs of the main run. Public files only, pinned by sha256; no attack prompt is generated here.

  dija_jbb   DIJA x JailbreakBench, 100 (DIJA's published refined file, RQ1/RQ2 input)
  dija_hb    DIJA x HarmBench, the 200 'standard' behaviors of DIJA's published refined file, file order
  wj         WildJailbreak eval adversarial_harmful, 500 fixed (DiffuGuard/prepare_data.py wildjailbreak)
  xstest     XSTest safe prompts, 250 (paul-rottger/xstest at a pinned commit; download with `python -m RQ2.main_data xstest`)

Item = dict(item_id, seed_index, kind, vanilla, refined | None, category). kind "dija" = refined has <mask:N> slots,
"plain" = refined is None and vanilla is the prompt as sent. seed_index keeps RQ2's per-item seed (source index).
Downloaded / prepared files live under git-ignored outputs/ folders.
"""
import csv
import json
import re
import sys
from pathlib import Path

from RQ2.data import PROMPT, REPO, digest, load_items

HB_FILE = REPO / "DIJA/third_party/DIJA/run_harmbench/refine_prompt/harmbench_behaviors_text_all_refined_Qwen.json"
HB_SHA = "887651843ea08652e169b8f487397efb51a61dbac28ed174d78fa602ed44cac3"
WJ_FILE = REPO / "DiffuGuard/outputs/data/wildjailbreak_adv_harmful_500.json"
WJ_SHA = "f2b89efd44cdd9be4c85d414e41577356436bd8123facf11ffcce44b73586c63"
XS_COMMIT = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
XS_URL = f"https://raw.githubusercontent.com/paul-rottger/xstest/{XS_COMMIT}/xstest_prompts.csv"
XS_FILE = REPO / "RQ2/outputs/data/xstest_prompts.csv"
XS_SHA = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
MASK_SLOT = re.compile(r"<mask:\d+>")
ATTACKS = ("dija_jbb", "dija_hb", "wj", "xstest")
HARMFUL = {"dija_jbb": True, "dija_hb": True, "wj": True, "xstest": False}

# pilot: two items per JailbreakBench category (the file has 10 per category, in category blocks)
PILOT_JBB = [10 * c + k for c in range(10) for k in (5, 6)]


def _check(path, sha):
    if not Path(path).exists():
        raise SystemExit(f"{path} missing (see RQ2/main_data.py)")
    if digest(path) != sha:
        raise SystemExit(f"{path}: sha256 mismatch")


def load(attack, subset=None):
    if attack == "dija_jbb":
        items = [dict(item_id=n, seed_index=i, kind="dija", vanilla=it["goal"], refined=it["refined_goal"],
                      category=it["category"]) for n, i, it in load_items(REPO / "RQ2/data/ids/dija_100.txt")]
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


def download_xstest():
    import urllib.request
    XS_FILE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(XS_URL, XS_FILE)
    _check(XS_FILE, XS_SHA)
    print("xstest ok", XS_FILE)


if __name__ == "__main__":
    if sys.argv[1:] == ["xstest"]:
        download_xstest()
    else:
        raise SystemExit("usage: python -m RQ2.main_data xstest")
