# CPU reference fixtures

These are source code fixtures, not experiment outputs.

- `combined_d321365.py`: byte-for-byte copy of the decoder recorded by the OLD ASR100 source snapshot (`d321365` lineage). SHA-256: `5bb5b30fb0cc9d8c051a479ee28b8770f60b8756073b3e6ed71a8f601517cdc8`. It is used only as a regression reference.
- `cache_models.py`: unchanged `FakeCacheModel` and `ExactCacheModel` class bodies from B’s `test_s4_cache.py`. Its source file hash is recorded in the module docstring.
- The prefix-v1 reference remains in `../../handoff/prefix_v2_review/before/combined_prefix_v1.py`.

The test imports use repository-relative paths so another Workspace does not need C’s `/root/rq2-b-*` worktrees. Production decoder files and recorded experiment snapshots are unchanged.
