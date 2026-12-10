#!/usr/bin/env bash
# One-time setup of a Vast.ai GPU instance for the main run (docs/PLAN.md). Safe to run again.
# Before: the A2D adapter is copied to /root/a2d_adapter, and /root/main.env holds OPENAI_API_KEY,
# JUDGE_MODEL=gpt-6-luna (judging only) and HF_TOKEN (WildJailbreak is a gated dataset). Keys are never printed.
#   bash scripts/vast/setup.sh    # clone, environment, model, data, tests   (BR=<branch>, default main)
set -euo pipefail
BR="${BR:-main}"
REPO=/root/DLM_safety_code
LLADA_REV=08b83a6feb34df1a6011b80c3c00c7563e963b07
A2D_SHA=69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c
log() { echo "[setup $(date -u +%H:%M:%S)] $*"; }

command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux >/dev/null || true; }

[ -d "$REPO/.git" ] || git clone -q https://github.com/sungminchoi0124/DLM_safety_code.git "$REPO"
cd "$REPO"
git fetch -q origin && git checkout -q "$BR" && git pull -q --ff-only
git submodule update --init -q
log "code $(git rev-parse --short HEAD)"
# keys arrive in /root/main.env (through ssh stdin); the repo's .env is git-ignored
if [ -f /root/main.env ]; then (umask 077; cp /root/main.env .env); fi

# venv on top of the image's CUDA torch; numpy pin relaxed to <2 so newer Python versions also install
if [ ! -x /root/venv/bin/python ]; then python3 -m venv --system-site-packages /root/venv; fi
PY=/root/venv/bin/python
sed 's/^numpy==.*/numpy>=1.24,<2/' requirements.txt > /tmp/req_main.txt
$PY -m pip install -q -r /tmp/req_main.txt
$PY -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'transformers', transformers.__version__, 'numpy', numpy.__version__, 'gpus', torch.cuda.device_count())"
$PY -m pip freeze > /root/env_freeze_main.txt

HF_TOKEN="$(grep -E '^HF_TOKEN=' .env 2>/dev/null | cut -d= -f2- || true)"
export HF_TOKEN
$PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("GSAI-ML/LLaDA-8B-Instruct", revision="$LLADA_REV", local_dir="hf_models/LLaDA-8B-Instruct")
print("model ok")
EOF

[ -f outputs/data/xstest_prompts.csv ] || $PY -m dllm_safety.benchmarks prepare xstest
[ -f outputs/data/wildjailbreak_adv_harmful_500.json ] || $PY -m dllm_safety.benchmarks prepare wj
$PY -m dllm_safety.benchmarks check
[ -f outputs/sri_calib/prompts.json ] || $PY -m dllm_safety.sri.calib_data

if [ -f /root/a2d_adapter/adapter_model.safetensors ]; then
  echo "$A2D_SHA  /root/a2d_adapter/adapter_model.safetensors" | sha256sum -c -
else
  log "A2D adapter missing: copy it to /root/a2d_adapter first"; exit 1
fi
for A in 0 A E; do
  f=outputs/sri_calib/${A}_s0/sri_calib.pt
  [ -f "$f" ] && log "SRI guard $A: $(sha256sum "$f" | cut -c1-12)" || log "SRI guard $A missing -> run with --with-sri-calib"
done

$PY -m pytest -q -p no:cacheprovider tests 2>&1 | tail -2
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /root | tail -1
log "setup done"
