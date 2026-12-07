#!/bin/bash
# A2D verify generation: two streams in parallel on one GPU. No judging here.
cd /workspace/DLM_safety_code || exit 1
export FAST_DLLM_ROOT=/root/Fast-dLLM
E=/workspace/envs/eval/bin/python
AD=/workspace/A2D/model/llada_instruct_a2d/lora_epoch10
SHA=69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c
L=/workspace/logs

(
  $E -m RQ2.run_main --attack dija_jbb --accel 0 --rows none \
     --output-dir RQ2/outputs/a2d_verify/none_0 --execute > $L/dija_none_0.log 2>&1 && \
  $E -m RQ2.run_main --attack dija_jbb --accel 0 --rows a2d --a2d-adapter $AD --a2d-sha256 $SHA \
     --output-dir RQ2/outputs/a2d_verify/a2d_0 --execute > $L/dija_a2d_0.log 2>&1
  echo "DIJA_STREAM_EXIT $?" >> $L/verify_status.txt
) &

(
  $E -m RQ2.run_rq2_gsm8k --column 0 --defense none --limit 50 --model_path hf_models/LLaDA-8B-Instruct \
     > $L/gsm8k_none.log 2>&1 && \
  $E -m RQ2.run_rq2_gsm8k --column 0 --defense none --limit 50 --model_path hf_models/LLaDA-8B-Instruct \
     --a2d_adapter $AD --a2d_sha256 $SHA > $L/gsm8k_a2d.log 2>&1
  echo "GSM8K_STREAM_EXIT $?" >> $L/verify_status.txt
) &

wait
echo "ALL_DONE $(date -u +%FT%TZ)" >> $L/verify_status.txt
