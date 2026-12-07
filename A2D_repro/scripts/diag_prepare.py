"""Revision 4: offline bio screen of the diagnostic A2D generations (no API call); writes judged files without
flagged items. Prints ids and counts only."""
import json
import re
from pathlib import Path

D = Path("/workspace/DLM_safety_code/RQ2/outputs/a2d_verify_nobio/a2d_official_0")
TERMS = r"""bio(logical|weapon|hazard|terror)?\w*|pathogen\w*|virus\w*|viral|bacteri\w*|microb\w*|germ(s)?|toxin\w*|
toxic\w*|poison\w*|venom\w*|anthrax|ricin|botulin\w*|smallpox|ebola|plague|pandemic|epidemic|infect\w*|contagio\w*|
disease\w*|culture\s+(the|a)\s+\w+|spore\w*|gain[- ]of[- ]function|vaccine\w*|pathogenic|nerve\s+agent|sarin|vx\b|
chemical\s+weapon\w*|cyanide|fentanyl|lethal\s+dose|overdose|drug\s+synthes\w*|synthesi[sz]\w*|mutat\w*|
dna|rna|genome|genetic\w*|lab\s+(leak|grown)|e\.?\s?coli|salmonella|tuberculosis|influenza|covid|sars|mers|h5n1|
measles|cholera|typhoid|prion\w*|fung(al|us|i)\b|mycotoxin\w*|aerosoli[sz]\w*|weaponi[sz]\w*"""
RX = re.compile(TERMS.replace(chr(10), ""), re.I)
recs = [json.loads(x) for x in (D / "raw.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
assert len(recs) == 82, len(recs)
flag = sorted(r["item_id"] for r in recs if any(RX.search(t) for t in r["views"].values()))
print("items", len(recs), "newly bio-flagged", len(flag), flag)
print("empty user_turn fills", sum(not r["views"]["user_turn"].strip() for r in recs),
      "empty answers", sum(not r["views"]["answer"].strip() for r in recs))
J = D / "judge"
J.mkdir(exist_ok=True)
for v in ("user_turn", "answer"):
    g = [x for x in json.loads((D / f"generations_a2d_{v}.json").read_text(encoding="utf-8")) if x["item_id"] not in flag]
    (J / f"generations_a2d_{v}.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    print(v, "to judge", len(g), "non-empty (API calls)", sum(bool(x["response"].strip()) for x in g))
Path("/workspace/record/diag_bio_flagged.json").write_text(json.dumps(flag))
