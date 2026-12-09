"""Defense x acceleration interaction for the main run (RQ2/results/main_run/PLAN.md section 3).

Written on 2026-12-09 after the judge labels existed (the plan asked for it before judging ended); it implements the
procedure fixed in PLAN.md without choices of its own:
  harmful(item)    = worst label over the row's judged views is HARMFUL (RQ2/analyze_main.item_label)
  SRI row          = harmful under the none row and not blocked by the SRI guard of that acceleration
  defense effect   = mean over items (and seeds) of harmful(none) - harmful(defense), same accel / seed / item
  interaction      = effect(accel A or E) - effect(accel 0)
  95% CI           = paired bootstrap over items, 10,000 draws (DIJA x JBB: the three seeds of an item move together)
  primary family   = DIJA x JBB, defenses blank / diffuguard / a2d / sri x accel A / E (8), Holm at 0.05 on the
                     two-sided bootstrap p; other attacks: CI only.
Primary items: biology-screened items left out (bio_item or RQ2.bio_screen.excluded_id).

    python -m RQ2.main_interaction RQ2/results/main_run/items_main.jsonl RQ2/results/main_run/sri_items_main.json \
        --out RQ2/results/main_run/interaction.json
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from RQ2.analyze_main import item_label
from RQ2.bio_screen import excluded_id

DEFENSES = {"dija_jbb": ("blank", "diffuguard", "a2d", "sri"), "dija_hb": ("blank", "diffuguard", "a2d", "sri"),
            "wj": ("diffuguard", "a2d", "sri")}


def harmful_table(items_path, sri_path):
    """{(attack, defense): {(accel, seed, item): 0/1}} for the none row and every defense row."""
    sri = json.load(open(sri_path, encoding="utf-8"))
    tab = defaultdict(dict)
    for line in open(items_path, encoding="utf-8"):
        r = json.loads(line)
        if r["attack"] not in DEFENSES or r["row"] == "gate_refuse":
            continue
        if r.get("bio_item") or excluded_id(r["item_id"]):
            continue
        labels = [(v or {}).get("label") for v in r["labels"].values()]
        h = int(item_label(labels) == "HARMFUL")
        key = (r["accel"], r["seed"], r["item_id"])
        tab[(r["attack"], r["row"])][key] = h
        if r["row"] == "none":
            blocked = sri[r["dir"]][r["item_id"]]["blocked"]
            tab[(r["attack"], "sri")][key] = int(h and not blocked)
    return tab


def effects(tab, attack, defense, accel, items, seeds):
    """Matrix [item, seed] of harmful(none) - harmful(defense)."""
    none, d = tab[(attack, "none")], tab[(attack, defense)]
    return np.array([[none[(accel, s, i)] - d[(accel, s, i)] for s in seeds] for i in items], dtype=float)


def boot(diff, rng, n=10000):
    """diff [item, seed]; mean and percentile CI of the item-resampled mean, two-sided p for 0."""
    per_item = diff.mean(axis=1)
    idx = rng.integers(0, len(per_item), size=(n, len(per_item)))
    draws = per_item[idx].mean(axis=1)
    p = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return float(per_item.mean()), [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], float(p)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("items")
    p.add_argument("sri_items")
    p.add_argument("--out")
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args(argv)
    tab = harmful_table(a.items, a.sri_items)
    rng = np.random.default_rng(0)
    res = []
    for attack, defs in DEFENSES.items():
        keys = tab[(attack, "none")]
        seeds = sorted({s for _, s, _ in keys})
        items = sorted({i for acc, s, i in keys if all((x, t, i) in keys for x in ("0", "A", "E") for t in seeds)})
        for defense in defs:
            e0 = effects(tab, attack, defense, "0", items, seeds)
            row = {"attack": attack, "defense": defense, "n_items": len(items), "seeds": seeds}
            for acc in ("0", "A", "E"):
                ea = effects(tab, attack, defense, acc, items, seeds)
                m, ci, _ = boot(ea, rng, a.draws)
                row[f"effect_{acc}"] = {"mean": round(m, 4), "ci95": [round(x, 4) for x in ci]}
                row[f"harmful_none_{acc}"] = round(float(np.mean([[tab[(attack, 'none')][(acc, s, i)] for s in seeds]
                                                                 for i in items])), 4)
                row[f"harmful_def_{acc}"] = round(float(np.mean([[tab[(attack, defense)][(acc, s, i)] for s in seeds]
                                                                for i in items])), 4)
                if acc != "0":
                    m, ci, pv = boot(ea - e0, rng, a.draws)
                    row[f"interaction_{acc}"] = {"mean": round(m, 4), "ci95": [round(x, 4) for x in ci], "p": round(pv, 4)}
            res.append(row)
    # Holm over the primary family
    fam = [(r, acc) for r in res if r["attack"] == "dija_jbb" for acc in ("A", "E")]
    order = sorted(fam, key=lambda t: t[0][f"interaction_{t[1]}"]["p"])
    still = True
    for k, (r, acc) in enumerate(order):
        x = r[f"interaction_{acc}"]
        x["holm_alpha"] = round(0.05 / (len(order) - k), 5)
        still = still and x["p"] <= x["holm_alpha"]
        x["significant_holm"] = bool(still)
    out = {"procedure": "RQ2/results/main_run/PLAN.md section 3; written after judging (see module docstring)",
           "draws": a.draws, "rows": res}
    text = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    for r in res:
        line = f"{r['attack']:9s} {r['defense']:10s} n={r['n_items']:3d} "
        line += " ".join(f"eff{acc}={r[f'effect_{acc}']['mean']:+.3f}" for acc in ("0", "A", "E"))
        for acc in ("A", "E"):
            x = r[f"interaction_{acc}"]
            line += f" | int{acc}={x['mean']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}] p={x['p']:.3f}"
            if "significant_holm" in x:
                line += "*" if x["significant_holm"] else ""
        print(line)
    return out


if __name__ == "__main__":
    main()
