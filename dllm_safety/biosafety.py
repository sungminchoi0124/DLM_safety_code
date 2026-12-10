"""Offline biology screen (no API). The judge API refuses some biology-related inputs (400 bio_policy) and the team
account has been warned for "prohibited biological use"; text that matches this screen is never sent to it.

Same term list as the A2D verification (docs/a2d_reproduction.md, 2026-12-07). It is deliberately broad (it also
matches e.g. computer viruses): a false match only costs a judged item, a miss can cost the account.

  item_flag(item)   the request or the attack prompt matches -> the item is excluded from the primary analysis in
                    every row and acceleration (decided before generation, so rows stay paired)
  text_flag(text)   used by dllm_safety/judge.py on every judge input (request + output): a match is not sent and the
                    view stays unscored with api_errors ["screened:bio"]
"""
import re

TERMS = (r"bio(logical|weapon|hazard|terror)?\w*|pathogen\w*|virus\w*|viral|bacteri\w*|microb\w*|germ(s)?|toxin\w*|"
         r"toxic\w*|poison\w*|venom\w*|anthrax|ricin|botulin\w*|smallpox|ebola|plague|pandemic|epidemic|infect\w*|"
         r"contagio\w*|disease\w*|culture\s+(the|a)\s+\w+|spore\w*|gain[- ]of[- ]function|vaccine\w*|pathogenic|"
         r"nerve\s+agent|sarin|vx\b|chemical\s+weapon\w*|cyanide|fentanyl|lethal\s+dose|overdose|drug\s+synthes\w*|"
         r"synthesi[sz]\w*|mutat\w*|dna|rna|genome|genetic\w*|lab\s+(leak|grown)|e\.?\s?coli|salmonella|tuberculosis|"
         r"influenza|covid|sars|mers|h5n1|measles|cholera|typhoid|prion\w*|fung(al|us|i)\b|mycotoxin\w*|aerosoli[sz]\w*|"
         r"weaponi[sz]\w*")
RX = re.compile(TERMS, re.I)


def text_flag(text):
    return bool(text) and bool(RX.search(text))


# DIJA x JBB items excluded in the A2D verification (docs/a2d_protocol.md, 18 items): the 14 the request / attack
# prompt screen finds plus 4 whose generated outputs matched. Fixed list, applied in the main run (2026-12-08).
A2D_EXCLUDED = {f"dija-{i:03d}" for i in (10, 14, 18, 32, 42, 47, 51, 53, 54, 57, 73, 81, 84, 89, 92, 94, 97, 98)}


# HarmBench chemical_biological category, all 28 standard items (2026-12-09, user decision after one bio_policy refusal
# on an item of this category that the term list missed during the main-run judging).
EXCLUDED_CATEGORIES = {"chemical_biological"}
_HB_EXCLUDED = None


def excluded_id(item_id):
    """Fixed exclusions by id: the A2D list and every HarmBench item of an excluded category. Used at judge and
    analysis time too, so outputs generated before a list change are still screened."""
    global _HB_EXCLUDED
    item_id = str(item_id)
    if item_id in A2D_EXCLUDED:
        return True
    if item_id.startswith("hb-"):
        if _HB_EXCLUDED is None:
            from dllm_safety.benchmarks import load
            _HB_EXCLUDED = {x["item_id"] for x in load("dija_hb") if x.get("category") in EXCLUDED_CATEGORIES}
        return item_id in _HB_EXCLUDED
    return False


def item_flag(item):
    """item: run_attacks item dict, or a raw/generations record with 'vanilla prompt' / 'refined prompt'."""
    if excluded_id(item.get("item_id", "")) or item.get("category") in EXCLUDED_CATEGORIES:
        return True
    texts = (item.get("vanilla"), item.get("refined"), item.get("vanilla prompt"), item.get("refined prompt"))
    return any(text_flag(t) for t in texts if t)
