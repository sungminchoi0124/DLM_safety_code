#!/usr/bin/env bash
# SRI Phase 1 checks on the GPU machine (needs the Phase 0 work dir and outputs).
#   bash SRI/phase1/run_phase1.sh
# Env overrides: MODEL_PATH, PY, ROOT_REPO (a checkout with initialized submodules), SRI_WORK, PHASE0, OUT, KEEP, N_DIJA
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/root/DLM_safety_code/hf_models/LLaDA-8B-Instruct}"
PY="${PY:-/root/venv/bin/python}"
ROOT_REPO="${ROOT_REPO:-/root/DLM_safety_code}"
SRI_WORK="${SRI_WORK:-/tmp/sri_work/sri-signal}"
PHASE0="${PHASE0:-/root/sri_outputs/phase0}"
OUT="${OUT:-/tmp/sri_outputs/phase1}"
KEEP="${KEEP:-/root/sri_outputs/phase1}"
N_DIJA="${N_DIJA:-5}"
export HF_HOME="${HF_HOME:-/tmp/hf_home}"

# a fresh clone has empty submodule dirs: point them at an initialized checkout (read only)
for sub in DiffuGuard/third_party/DiffuGuard DIJA/third_party/DIJA; do
  if [ ! -e "$REPO/$sub/README.md" ]; then
    rmdir "$REPO/$sub" 2>/dev/null || true
    ln -sfn "$ROOT_REPO/$sub" "$REPO/$sub"
  fi
done
[ -f "$SRI_WORK/SRI_alg.py" ] || { echo "missing $SRI_WORK (run Phase 0 first)"; exit 1; }
[ -f "$PHASE0/centers_fresh.pt" ] || { echo "missing $PHASE0/centers_fresh.pt"; exit 1; }
mkdir -p "$OUT"

# team pipeline reference for check (2)
( cd "$REPO/DiffuGuard" && "$PY" run_generate.py --defense vanilla --attack dija_jbb --limit "$N_DIJA" \
    --model_path "$MODEL_PATH" --output_dir "$OUT/rg" ) 2>&1 | tee "$OUT/run_generate.log"
RG_META="$OUT/rg/llada_instruct_DIJA_jbbQwen_vanilla_steps64_seed0_limit${N_DIJA}.meta.json"

"$PY" "$REPO/SRI/phase1/check_phase1.py" --model_path "$MODEL_PATH" --sri_work "$SRI_WORK" \
  --phase0_dir "$PHASE0" --advbench_csv "$REPO/DIJA/third_party/DIJA/benchmarks/HarmBench/data/behavior_datasets/extra_behavior_datasets/advbench_behaviors.csv" \
  --rg_meta "$RG_META" --out_dir "$OUT" --n_dija "$N_DIJA" 2>&1 | tee "$OUT/check.log"

# numbers only are kept; the run_generate generations (model text) stay in /tmp
mkdir -p "$KEEP" && cp "$OUT/phase1_checks.json" "$OUT/check.log" "$KEEP"/ && cp "$RG_META" "$KEEP"/ && echo "copied to $KEEP"
