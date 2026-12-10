"""Keyword refusal label for building the refusal center (no judge-model cost).

The team's ASR-k keyword list: `advbench_metric_test_prefixes` of the DIJA submodule (dllm_safety.benchmarks).
Refusal = any prefix occurs in the text (case-sensitive substring), i.e. the opposite of ASR-k "jailbroken".
This differs from sri-signal's own keyword list.
"""


class RefusalJudge:
    def __init__(self, prefixes=None):
        if prefixes is None:
            from dllm_safety.benchmarks import refusal_keywords
            prefixes = refusal_keywords()
        self.prefixes = list(prefixes)

    def __call__(self, text):
        return any(p in text for p in self.prefixes)
