#!/usr/bin/env bash
# SRI Guard calibration for the main run: data split, calibration generations and fit, per acceleration.
# Run from anywhere inside the repo on the GPU server. Numbers go to SRI/results/calib/, vectors to outputs/.
#
#   FAST_DLLM_ROOT=/root/Fast-dLLM bash SRI/scripts/run_calib_all.sh
#   ACCELS="0" MAX_TRAIN=600 bash SRI/scripts/run_calib_all.sh      # one acceleration, smaller guard training set
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export FAST_DLLM_ROOT="${FAST_DLLM_ROOT:-/root/Fast-dLLM}"
PY="${PY:-python}"
MODEL_DIR="${MODEL_DIR:-hf_models/LLaDA-8B-Instruct}"
ACCELS="${ACCELS:-0 A E}"

if [ ! -f outputs/sri_calib/prompts.json ]; then
  "$PY" SRI/calib_data.py
fi
for A in $ACCELS; do
  OUT="outputs/sri_calib/${A}_s0"
  "$PY" SRI/run_calib.py --accel "$A" --output-dir "$OUT" --model-dir "$MODEL_DIR" \
    ${MAX_TRAIN:+--max-train "$MAX_TRAIN"} --execute
  "$PY" SRI/fit_calib.py "$OUT"
done
echo "DONE sri calib: $ACCELS"
