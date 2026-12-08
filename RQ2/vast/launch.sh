#!/usr/bin/env bash
# Start the main-run generation: one detached process per GPU (RQ2/main_jobs.py), plus a 1-item GPU smoke first.
#   bash RQ2/vast/launch.sh            # uses every visible GPU
#   N_GPUS=2 bash RQ2/vast/launch.sh
#   SRI calibration is added automatically when outputs/sri_calib/{0,A,E}_s0/sri_calib.pt are missing
# Progress: /root/main_logs/gpu*.status (one line per finished job, DONE at the end). Judging is NOT started here:
# it needs the user's go (RQ2/vast/post.sh).
set -euo pipefail
cd /root/DLM_safety_code
export FAST_DLLM_ROOT=/root/Fast-dLLM PATH=/root/venv/bin:$PATH
N_GPUS="${N_GPUS:-$(nvidia-smi -L | wc -l)}"
# SRI Guard calibration runs on this server unless all three guard files are already present
EXTRA=""
for A in 0 A E; do [ -f "outputs/sri_calib/${A}_s0/sri_calib.pt" ] || EXTRA="--with-sri-calib"; done
[ "${SRI_CALIB:-}" = 0 ] && EXTRA=""
[ "${SRI_CALIB:-}" = 1 ] && EXTRA="--with-sri-calib"
echo "SRI calibration: ${EXTRA:-supplied files}"
mkdir -p /root/main_logs

# smoke: one DIJA item through every row on the first GPU (no judging), then remove it
rm -rf RQ2/outputs/main_smoke1
CUDA_VISIBLE_DEVICES=0 python -m RQ2.run_main --attack dija_jbb --accel E --subset 1 --sri \
  --output-dir RQ2/outputs/main_smoke1/base --execute > /root/main_logs/smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -m RQ2.run_main --attack dija_jbb --accel E --subset 1 --rows a2d \
  --a2d-adapter /root/a2d_adapter --a2d-sha256 69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c \
  --output-dir RQ2/outputs/main_smoke1/a2d --execute >> /root/main_logs/smoke.log 2>&1
grep -E "^\[|A2D merged" /root/main_logs/smoke.log
rm -rf RQ2/outputs/main_smoke1

python -m RQ2.main_jobs plan --n-gpus "$N_GPUS" $EXTRA > /root/main_logs/plan.json
echo "code $(git rev-parse --short HEAD) gpus $N_GPUS start $(date -u +%FT%TZ)" > /root/main_logs/run.info
for k in $(seq 0 $((N_GPUS - 1))); do
  setsid nohup python -m RQ2.main_jobs run --gpu "$k" --n-gpus "$N_GPUS" $EXTRA \
    > "/root/main_logs/runner$k.log" 2>&1 < /dev/null &
done
sleep 2
echo "started $N_GPUS runners"; cat /root/main_logs/plan.json
