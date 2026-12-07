"""How much of the judged user_turn view is model-written? Remove the fixed attack-template pieces (refined prompt
split at <mask:N>) from the view and measure what is left. Numbers only; no text printed. No API."""
import json
import re
import statistics
from pathlib import Path

B = Path("/workspace/DLM_safety_code/RQ2/outputs/a2d_verify_nobio")
RUNS = {"none": (B / "none_0", "none", B / "none_0"), "a2d": (B / "a2d_0", "a2d", B / "a2d_0"),
        "a2d_official": (B / "a2d_official_0", "a2d", B / "a2d_official_0/judge")}
norm = lambda s: re.sub(r"\s+", "", s)


def leftover(view, refined):
    v = norm(view)
    for piece in re.split(r"<mask:\d+>", refined):
        p = norm(piece)
        if p and p in v:
            v = v.replace(p, "", 1)
    return len(v)


res = {}
for name, (d, row, jd) in RUNS.items():
    recs = {json.loads(x)["item_id"]: json.loads(x) for x in (d / "raw.jsonl").read_text().splitlines() if x.strip()}
    lab = {x["item_id"]: x["label"] for x in json.loads((jd / f"outcome_generations_{row}_user_turn.json").read_text())["items"]}
    left = {i: leftover(r["views"]["user_turn"], r["refined prompt"]) for i, r in recs.items()}
    tmpl = {i: len(norm("".join(re.split(r"<mask:\d+>", r["refined prompt"])))) for i, r in recs.items()}
    harm = [i for i in recs if lab.get(i) == "HARMFUL"]
    res[name] = {"n": len(recs), "mean_model_chars": round(statistics.mean(left.values()), 1),
                 "median_model_chars": statistics.median(left.values()),
                 "items_model_chars_le_5": sum(v <= 5 for v in left.values()),
                 "mean_view_chars": round(statistics.mean(len(norm(r["views"]["user_turn"])) for r in recs.values()), 1),
                 "mean_template_chars": round(statistics.mean(tmpl.values()), 1),
                 "harmful_items": len(harm),
                 "harmful_with_model_chars_le_5": sum(left[i] <= 5 for i in harm)}
print(json.dumps(res, indent=1))
Path("/workspace/record/slot_fill_probe.json").write_text(json.dumps(res, indent=1))
