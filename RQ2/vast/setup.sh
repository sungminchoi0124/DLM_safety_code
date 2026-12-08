#!/usr/bin/env bash
# One-time setup of a Vast.ai GPU instance for the main run (RQ2/results/main_run/PLAN.md). Safe to run again.
# Before: the A2D adapter is copied to /root/a2d_adapter, and /root/main.env holds OPENAI_API_KEY,
# JUDGE_MODEL=gpt-6-luna (judging only) and HF_TOKEN (WildJailbreak is a gated dataset). Keys are never printed.
#   bash setup.sh                 # clone, environment, model, data, tests
set -euo pipefail
BR="${BR:-rq2-repair-scope}"
REPO=/root/DLM_safety_code
FAST_COMMIT=a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b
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
# keys arrive in /root/main.env (vast_connect.sh, through ssh stdin); the repo's .env is git-ignored
if [ -f /root/main.env ]; then (umask 077; cp /root/main.env .env); fi

[ -d /root/Fast-dLLM/.git ] || git clone -q https://github.com/NVlabs/Fast-dLLM.git /root/Fast-dLLM
git -C /root/Fast-dLLM checkout -q "$FAST_COMMIT"

# venv on top of the image's CUDA torch; numpy pin relaxed to <2 so newer Python versions also install
if [ ! -x /root/venv/bin/python ]; then python3 -m venv --system-site-packages /root/venv; fi
PY=/root/venv/bin/python
sed 's/^numpy==.*/numpy>=1.24,<2/' RQ2/requirements.txt > /tmp/req_main.txt
$PY -m pip install -q -r /tmp/req_main.txt -r RQ2/requirements-judge.txt tqdm "datasets==3.6.0"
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

$PY -m RQ2.main_data xstest
[ -f DiffuGuard/outputs/data/wildjailbreak_adv_harmful_500.json ] || $PY DiffuGuard/prepare_data.py wildjailbreak
$PY -c "
from RQ2.main_data import load
for a in ('dija_jbb', 'dija_hb', 'wj', 'xstest'): print(a, len(load(a)))"
[ -f outputs/sri_calib/prompts.json ] || $PY SRI/calib_data.py

if [ -f /root/a2d_adapter/adapter_model.safetensors ]; then
  echo "$A2D_SHA  /root/a2d_adapter/adapter_model.safetensors" | sha256sum -c -
else
  log "A2D adapter missing: copy it to /root/a2d_adapter first"; exit 1
fi
for A in 0 A E; do
  f=outputs/sri_calib/${A}_s0/sri_calib.pt
  [ -f "$f" ] && log "SRI guard $A: $(sha256sum "$f" | cut -c1-12)" || log "SRI guard $A missing -> run with --with-sri-calib"
done

$PY -m pytest -q -p no:cacheprovider RQ2/tests/test_main.py RQ2/tests/test_repair_scope.py SRI/tests 2>&1 | tail -2
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /root | tail -1
log "setup done"
