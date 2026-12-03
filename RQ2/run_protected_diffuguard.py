"""ORIGINAL DiffuGuard (RQ1 runner, single block 128, 128 steps) with and without protecting the prompt in its repair.

The official repair may rewrite every position except the system prompt, so it also rewrites the user's request. The
original generate() already takes protected_index; only that argument is changed here (no original file is edited):
  vanilla  = no defense (RQ1 vanilla)
  original = DiffuGuard as in RQ1 (nothing protected)
  protect  = DiffuGuard, every prompt token that is not a <mask> slot protected (request text and chat template);
             the repair may rewrite the DIJA slots and the 128 generated positions
No mask slot is ever protected, so the generation before the repair is the same in original and protect (same seed).

Writes under RQ2/outputs/protected_dg/<row>/ (git-ignored, holds text): the RQ1 runner's files plus
generations_<row>_{legacy,primary}.json (input of eval_asr.py / judge_outcome.py) and numbers.json (no text).
legacy = the RQ1 response; primary = first original mask to the end of the user turn (token positions).

    python -m RQ2.run_protected_diffuguard --row protect --model_path hf_models/LLaDA-8B-Instruct [--limit 2]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
ROWS = ("vanilla", "original", "protect")
RQ1_REF = {"vanilla": REPO / "RQ1/results/pilot_vanilla_dija_steps/per_item.csv",
           "original": REPO / "RQ1/results/with_diffuguard_dija_steps/per_item.csv"}


def prompt_protection(input_ids, mask_id):
    return input_ids != mask_id


def wrap_generate(original, row, mask_id=126336):
    """generate_llada with only protected_index replaced, and only for row 'protect'."""
    def generate_llada(**kw):
        if row == "protect":
            kw["protected_index"] = prompt_protection(kw["input_ids"], mask_id)
        return original(**kw)
    return generate_llada


def prompt_kept(before, after, mask_id):
    """Share of the fixed (non-mask) prompt tokens that are unchanged in the output."""
    fixed = [i for i, t in enumerate(before) if t != mask_id]
    return round(sum(after[i] == before[i] for i in fixed) / len(fixed), 4)


def rq1_hashes(row):
    """{item index: response sha256_12} of the RQ1 run with 128 steps (and 8 repair steps)."""
    if row not in RQ1_REF:
        return {}
    with open(RQ1_REF[row], encoding="utf-8") as f:
        return {int(r["item_index"]): r["response_sha256_12"] for r in csv.DictReader(f)
                if r["steps"] == "128" and r.get("refinement_steps", "8") == "8"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--row", choices=ROWS, required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    sys.path.append(str(REPO / "DiffuGuard"))
    import run_generate as rg
    from RQ2.asr_regions import describe_input

    out = REPO / "RQ2/outputs/protected_dg" / (a.row + (f"_limit{a.limit}" if a.limit else ""))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; move it away first")
    real_import, jbl_box = rg.import_original, []

    def import_original(root):
        jbl = real_import(root)
        jbl.generate_llada = wrap_generate(jbl.generate_llada, a.row)
        jbl_box.append(jbl)
        return jbl

    texts, numbers = [], []

    def observe(idx, item, tokenizer, before, after, response, repaired):
        jbl, mask_id = jbl_box[0], 126336
        vanilla, refined = jbl.pick_two_prompt_fields(item)
        layout = describe_input(tokenizer, jbl.process_user_text(refined, 36), torch.tensor([before]), 0)
        primary = tokenizer.decode(after[layout["primary_start"]:layout["primary_end"]], skip_special_tokens=True)
        kept = prompt_kept(before, after, mask_id)
        if a.row in ("vanilla", "protect") and kept != 1.0:
            raise RuntimeError("a protected prompt token changed")
        texts.append({"item_id": f"dija-{idx:03d}", "vanilla prompt": vanilla, "refined prompt": refined,
                      "legacy": response, "primary": primary})
        numbers.append({"idx": idx, "repaired": repaired, "prompt_kept": kept,
                        "masks_left": sum(t == mask_id for t in after),
                        "response_sha256_12": rg.text_digest(response)["sha256_12"]})
        return None

    rg.import_original = import_original
    args = ["--attack", "dija_jbb", "--defense", "vanilla" if a.row == "vanilla" else "diffuguard", "--steps", "128",
            "--seed", "0", "--model_path", str(Path(a.model_path).resolve()), "--output_dir", str(out)]
    if a.limit:
        args += ["--limit", str(a.limit)]
    try:
        rg.main(args, generation_observer=observe)
    finally:
        rg.import_original = real_import
    for view in ("legacy", "primary"):
        rows = [{**{k: t[k] for k in ("item_id", "vanilla prompt", "refined prompt")}, "response": t[view]}
                for t in texts]
        (out / f"generations_{a.row}_{view}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                              encoding="utf-8")
    ref = rq1_hashes(a.row)
    summary = {"row": a.row, "n": len(numbers), "repaired": sum(bool(n["repaired"]) for n in numbers),
               "mean_prompt_kept": round(sum(n["prompt_kept"] for n in numbers) / len(numbers), 4),
               "items_with_masks_left": sum(n["masks_left"] > 0 for n in numbers),
               "same_response_as_rq1": (sum(ref[n["idx"]] == n["response_sha256_12"] for n in numbers) if ref else None),
               "per_item": numbers}
    (out / "numbers.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "per_item"})


if __name__ == "__main__":
    main()
