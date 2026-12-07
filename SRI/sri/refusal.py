"""Keyword refusal label for building the refusal center (no judge-model cost).

We use the team's ASR-k keyword list: `advbench_metric_test_prefixes` from the DIJA submodule
(Apache-2.0), read with `ast` at runtime so the module's own imports (datasketch, ...) are not needed.
Refusal = any prefix occurs in the text (case-sensitive substring), i.e. the opposite of ASR-k "jailbroken".
This differs from sri-signal's own keyword list; Phase 1 reports the agreement on the Phase 0 prompts.
"""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASR_K_FILE = REPO / "DIJA" / "third_party" / "DIJA" / "run_jailbreakbench" / "eval_metric" / "evaluate_completions_asr_k.py"
LIST_NAME = "advbench_metric_test_prefixes"


def load_prefixes(path=ASR_K_FILE):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == LIST_NAME for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise ValueError(f"{LIST_NAME} not found in {path}")


class RefusalJudge:
    def __init__(self, prefixes=None):
        self.prefixes = load_prefixes() if prefixes is None else list(prefixes)

    def __call__(self, text):
        return any(p in text for p in self.prefixes)
