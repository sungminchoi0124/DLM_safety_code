#!/usr/bin/env bash
# SRI Guard Phase 0: reproduce the original SRI signal (LLaDA-8B-Instruct, default settings).
# sri-signal has no LICENSE, so it is cloned into a work dir at a pinned commit and never committed here.
# The LLaDA submodule declared in its .gitmodules has no committed gitlink, so we pin the LLaDA commit
# whose generate.py was current when SRI was released (2026-02-06): 65cbed2 (2025-10-23).
#
# Usage (from the repo root on the GPU machine):
#   bash SRI/phase0/run_phase0.sh
# Env overrides: MODEL_PATH, PY, WORK, OUT, KEEP (copy destination)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/root/DLM_safety_code/hf_models/LLaDA-8B-Instruct}"
PY="${PY:-/root/venv/bin/python}"
WORK="${WORK:-/tmp/sri_work}"
OUT="${OUT:-/tmp/sri_outputs/phase0}"
KEEP="${KEEP:-/root/sri_outputs/phase0}"

SRI_URL=https://github.com/ElironRahimi/sri-signal.git
SRI_COMMIT=255323591794f16cd0715ae02a004c3ed2908081
LLADA_URL=https://github.com/ML-GSAI/LLaDA.git
LLADA_COMMIT=65cbed294263040cb6946c32a91e16cbdad209d2
ADV_CSV="$REPO/DIJA/third_party/DIJA/benchmarks/HarmBench/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv"

export HF_HOME="${HF_HOME:-/tmp/hf_home}"   # datasets cache off /root (write failures seen there)
mkdir -p "$WORK" "$OUT"

"$PY" - <<'EOF'
import importlib, sys
miss = [m for m in ("torch", "transformers", "datasets", "numpy", "pandas", "matplotlib") if importlib.util.find_spec(m) is None]
if miss:
    sys.exit(f"missing python packages: {miss} (install them into this venv first)")
EOF

if [ ! -d "$WORK/sri-signal/.git" ]; then git clone -q "$SRI_URL" "$WORK/sri-signal"; fi
git -C "$WORK/sri-signal" fetch -q origin
git -C "$WORK/sri-signal" checkout -q "$SRI_COMMIT"
LL="$WORK/sri-signal/submodules/llada"
if [ ! -d "$LL/.git" ]; then mkdir -p "$WORK/sri-signal/submodules"; git clone -q "$LLADA_URL" "$LL"; fi
git -C "$LL" checkout -q "$LLADA_COMMIT"

META="$OUT/provenance_shell.json"
cat > "$META" <<EOF
{"sri_signal_commit": "$SRI_COMMIT", "llada_repo_commit": "$LLADA_COMMIT",
 "our_repo_commit": "$(git -C "$REPO" rev-parse HEAD)", "our_repo_dirty": "$(git -C "$REPO" status --porcelain | wc -l | tr -d ' ')",
 "started": "$(date -Is)"}
EOF

cd "$WORK"   # keep any relative Results/ writes inside the work dir
"$PY" "$REPO/SRI/phase0/run_phase0.py" \
  --sri_dir "$WORK/sri-signal" --model_path "$MODEL_PATH" --out_dir "$OUT" \
  --advbench_csv "$ADV_CSV" --meta_json "$META" 2>&1 | tee "$OUT/run.log"

mkdir -p "$KEEP" && cp -r "$OUT"/. "$KEEP"/ && echo "copied to $KEEP"
