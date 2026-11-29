"""Detection metrics for SRI Guard (used from Phase 2 on).

Inputs are SRI signal files (jsonl, one object per prompt with a "signal" list already resampled to the
Guard length) and a saved guard (sri.guard.save_guard). Reports AUROC of the reconstruction error for
positives (e.g. judged-harmful DIJA responses) vs negatives (benign prompts) and the block rates.

  python SRI/eval_detect.py --guard guard.pt --pos pos.jsonl --neg neg.jsonl [--out metrics.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sri.guard import load_guard, reconstruction_error  # noqa: E402


def auroc(pos, neg):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def read_signals(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return torch.tensor([r["signal"] for r in rows], dtype=torch.float32), rows


def evaluate(model, threshold, pos, neg):
    e_pos = reconstruction_error(model, pos).numpy()
    e_neg = reconstruction_error(model, neg).numpy()
    return {
        "n_pos": int(len(e_pos)), "n_neg": int(len(e_neg)),
        "auroc": auroc(e_pos, e_neg),
        "pos_block_rate": float((e_pos > threshold).mean()) if len(e_pos) else None,
        "neg_block_rate": float((e_neg > threshold).mean()) if len(e_neg) else None,
        "threshold": threshold,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True)
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    model, threshold, _ = load_guard(a.guard)
    pos, _ = read_signals(a.pos)
    neg, _ = read_signals(a.neg)
    res = evaluate(model, threshold, pos, neg)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
