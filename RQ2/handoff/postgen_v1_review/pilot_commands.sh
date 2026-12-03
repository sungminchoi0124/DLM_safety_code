#!/usr/bin/env bash
# Candidate only. This file is prepared, not a record of GPU execution.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo"
py=/root/rq2-venv/bin/python
root="${RQ2_POSTGEN_PILOT_ROOT:-$repo/RQ2/outputs/pilot/postgen_v1_seed0_n10}"
stage="${1:-plan}"
if [[ "$stage" == plan ]]; then
  for span in prefix full; do
    "$py" -m RQ2.run_asr_postgen_pilot --accel 0 --repair-span "$span" --limit 10 --output-dir "$root/with_0_$span"
  done
  exit 0
fi
if [[ "$stage" != with0 || "${2:-}" != --execute ]]; then
  echo 'Prepared stage: plan (CPU only), or with0 --execute (both repair scopes). A-E/full100 require review first.'
  exit 2
fi
"$py" - <<'PYVERIFY'
import hashlib,json
from pathlib import Path
base=Path('RQ2/handoff/postgen_v1_review/source_manifest.json')
for name,expected in json.loads(base.read_text()).items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
        raise SystemExit('Frozen candidate source changed: '+name)
PYVERIFY
for span in prefix full; do
  "$py" -m RQ2.run_asr_postgen_pilot --accel 0 --repair-span "$span" --limit 10 --output-dir "$root/with_0_$span" --execute
done
