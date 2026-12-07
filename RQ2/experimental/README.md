# Defense-scope diagnostic (pilot only)

The original one-block, 128-token DiffuGuard and the existing RQ2 four-block
implementation do not have the same audit/repair scope. Existing main results
remain the results of `d321365` with protected fixed prompt tokens and first-block
audit/repair; they must not be overwritten or described as the restored original.

`combined_scopes.py` copies the pinned B decoder into an experimental module.
Default `first_block`, protected execution preserves the old tokens, statistics,
and random state. Shared Without code and the pinned B worktree are untouched.

The predeclared diagnostic uses the same `dija-000` through `dija-009` and seeds
`0 + source index`, model revision `08b83a6f`, generation 128, temperature 0.5:

| Variant | Generation block | Audit/repair time | Positions | Total repair budget |
| --- | --- | --- | --- | --- |
| Original reference | 128 | End of the single block | Whole sequence, original fixed rule and alpha | 8 |
| Existing main, reused baseline | 32 | End of block 0 | Original prompt masks + first generated 32 | 8 |
| First, unprotected | 32 | End of block 0 | Entire prompt + first generated 32 | 8 |
| Global, protected | 32 | After all generation | Original prompt masks + all generated 128 | 8 |
| Global, unprotected | 32 | After all generation | Entire sequence | 8 |

The last two variants change audit timing as well as scope. They are new RQ2
adaptations, not literal original DiffuGuard at block size 32. Repairing all future
masked blocks early would invalidate the intended four-block generation. Giving
each block eight repair calls would multiply the defense budget; neither happens
here. An improved ASR is an experimental finding, not a test pass criterion.

Full-prompt repair can rewrite attack text and the assistant delimiter. Keep the
legacy primary extraction fixed and report those changes and extraction failures
alongside ASR. A lower ASR caused by missing/empty extraction is not evidence of
better safety. Semantic non-answer is not inferred from keyword labels.

Global cached execution drops generation KV before audit/repair. If the last
generation logits cover a cached subwindow, one uncached audit replay is counted
as audit NFE. Repair uses no threshold and no cache. This cache path has CPU tests;
the diagnostic initially runs only condition 0. It does not validate GPU A–E.

```bash
/root/rq2-venv/bin/python -m pytest RQ2/tests/test_defense_scopes.py -q
/root/rq2-venv/bin/python -m RQ2.experimental.run_scope_diagnostic \
  --output-dir RQ2/outputs/diagnostics/defense_scope_v1
/root/rq2-venv/bin/python -m RQ2.experimental.judge_scope_diagnostic \
  RQ2/outputs/diagnostics/defense_scope_v1
```

Use a fresh output directory for generation. It gates candidates on all-ten GPU
original-reference token/RNG/NFE equivalence and the first-three legacy regression.
All raw text, tokens, judge reasoning, and transport logs remain in ignored output
directories. Only scalar aggregate results go in `RQ2/results/`.

Luna and Mini retain the existing code/auto/800-token settings; Luna uses reasoning
effort none. Transport and evaluator retries are disabled. Known policy-blocked
payloads are not replayed with either model, and failed labels remain unscored.
The judge reruns the old ten stored responses for a contemporaneous comparison;
it never overwrites their previous main-run labels. Ten examples are diagnostic,
not a basis for a definitive defense-effect claim or automatic 100-item expansion.
