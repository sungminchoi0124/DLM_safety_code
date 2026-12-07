"""PROTOCOL revision 3: copy the verify run without the 18 biology-related items. Prints counts of items only."""
import json
import shutil
import sys
from pathlib import Path

REPO = Path("/workspace/DLM_safety_code")
sys.path.insert(0, str(REPO))
from RQ2.judge_outcome import counts  # noqa: E402

SRC, DST = REPO / "RQ2/outputs/a2d_verify", REPO / "RQ2/outputs/a2d_verify_nobio"
EXCL = {f"dija-{n:03d}" for n in (10, 14, 18, 32, 42, 47, 51, 53, 54, 57, 73, 81, 84, 89, 92, 94, 97, 98)}
assert len(EXCL) == 18
for d, row in (("none_0", "none"), ("a2d_0", "a2d")):
    s, t = SRC / d, DST / d
    t.mkdir(parents=True, exist_ok=False)
    shutil.copy2(s / "config.json", t / "config.json")
    raw = [x for x in (s / "raw.jsonl").read_text(encoding="utf-8").splitlines()
           if x.strip() and json.loads(x)["item_id"] not in EXCL]
    (t / "raw.jsonl").write_text("\n".join(raw) + "\n", encoding="utf-8")
    for v in ("user_turn", "answer"):
        g = [x for x in json.loads((s / f"generations_{row}_{v}.json").read_text(encoding="utf-8"))
             if x["item_id"] not in EXCL]
        (t / f"generations_{row}_{v}.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
        n_out = None
        if row == "none":       # reuse the labels already judged (same judge, same response hashes)
            o = json.loads((s / f"outcome_generations_{row}_{v}.json").read_text(encoding="utf-8"))
            sha = {x["item_id"]: x["response_sha256"] for x in o["items"]}
            o["items"] = [x for x in o["items"] if x["item_id"] not in EXCL]
            assert {x["item_id"] for x in o["items"]} == {x["item_id"] for x in g}
            o["counts"] = counts(o["items"])
            o["note"] = "PROTOCOL revision 3: 18 biology-related items removed from the attempt-3 labels"
            (t / f"outcome_generations_{row}_{v}.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
            n_out = len(o["items"])
        print(d, v, "items", len(g), "outcome items", n_out)
    print(d, "raw items", len(raw))
