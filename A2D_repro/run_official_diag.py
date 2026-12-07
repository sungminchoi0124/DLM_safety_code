"""A2D diagnostic (PROTOCOL revision 4): the A2D row of RQ2/run_main.py with the generation settings of the official
A2D DIJA evaluation (WonjeJeung/A2D DIJA/eval.sh, llada_instruct): one 128-token block, temperature 0.2. Everything
else is run_main's: same decoder (combined, fixed 128 steps, low-confidence one token per step), same prompts and
slot filling in the first (here: only) block, same seeds, same merged adapter. Only the 82 items kept by revision 3.

    FAST_DLLM_ROOT=/root/Fast-dLLM python A2D_repro/run_official_diag.py --a2d-adapter <dir> --a2d-sha256 <sha> \
        --output-dir RQ2/outputs/a2d_verify_nobio/a2d_official_0 --execute
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from RQ2 import run_main  # noqa: E402

EXCLUDED_BIO = {f"dija-{n:03d}" for n in (10, 14, 18, 32, 42, 47, 51, 53, 54, 57, 73, 81, 84, 89, 92, 94, 97, 98)}
OFFICIAL = dict(gen_length=128, block_length=128, temperature=0.2)

_load = run_main.load


def load_kept(attack, subset):
    items = [it for it in _load(attack, subset) if it["item_id"] not in EXCLUDED_BIO]
    assert len(items) == 82, len(items)
    return items


if __name__ == "__main__":
    assert run_main.GEN == dict(gen_length=128, block_length=32, temperature=0.5), "run_main GEN changed"
    run_main.GEN = OFFICIAL            # read by main() (config.json) and gen_settings()
    run_main.load = load_kept
    run_main.main(["--attack", "dija_jbb", "--accel", "0", "--rows", "a2d", *sys.argv[1:]])
