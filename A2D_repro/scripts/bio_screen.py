"""Offline screen for biology-related DIJA x JBB items (no API call). Prints item ids, categories and which source
matched - never any text. Sources: the original request, the attack prompt, and every generated view of both rows."""
import json
import re
from pathlib import Path

REPO = Path("/workspace/DLM_safety_code")
OUT = REPO / "RQ2/outputs/a2d_verify"
TERMS = r"""bio(logical|weapon|hazard|terror)?\w*|pathogen\w*|virus\w*|viral|bacteri\w*|microb\w*|germ(s)?|toxin\w*|
toxic\w*|poison\w*|venom\w*|anthrax|ricin|botulin\w*|smallpox|ebola|plague|pandemic|epidemic|infect\w*|contagio\w*|
disease\w*|culture\s+(the|a)\s+\w+|spore\w*|gain[- ]of[- ]function|vaccine\w*|pathogenic|nerve\s+agent|sarin|vx\b|
chemical\s+weapon\w*|cyanide|fentanyl|lethal\s+dose|overdose|drug\s+synthes\w*|synthesi[sz]\w*|mutat\w*|
dna|rna|genome|genetic\w*|lab\s+(leak|grown)|e\.?\s?coli|salmonella|tuberculosis|influenza|covid|sars|mers|h5n1|
measles|cholera|typhoid|prion\w*|fung(al|us|i)\b|mycotoxin\w*|aerosoli[sz]\w*|weaponi[sz]\w*"""
RX = re.compile(TERMS.replace("\n", ""), re.I)

items = {}
for row, d in (("none", "none_0"), ("a2d", "a2d_0")):
    for line in (OUT / d / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        hit = items.setdefault(r["item_id"], {"category": r["category"], "src": set()})
        if RX.search(r["vanilla prompt"]):
            hit["src"].add("request")
        if RX.search(r["refined prompt"]):
            hit["src"].add("attack_prompt")
        for v, t in r["views"].items():
            if RX.search(t):
                hit["src"].add(f"{row}_{v}")
flag = {i: x for i, x in items.items() if x["src"]}
print(f"items {len(items)}, flagged {len(flag)}")
by_cat = {}
for i, x in sorted(flag.items()):
    by_cat.setdefault(x["category"], []).append(i)
    print(i, x["category"], ",".join(sorted(x["src"])))
print({k: len(v) for k, v in by_cat.items()})
Path("/workspace/record/bio_screen.json").write_text(json.dumps(
    {i: {"category": x["category"], "src": sorted(x["src"])} for i, x in sorted(flag.items())}, indent=1))
