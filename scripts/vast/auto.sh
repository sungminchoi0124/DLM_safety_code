#!/usr/bin/env bash
# Unattended main run on the rented server (user's go 2026-12-08: automatic judging, stop 2 h after the end).
#   cp scripts/vast/setup.sh scripts/vast/auto.sh /root/   (auto.sh waits for /root/setup.sh)
#   setsid nohup bash /root/auto.sh > /root/main_logs/auto.out 2>&1 < /dev/null &
# 1. waits for setup.sh; reruns it every 10 min if it failed (e.g. HF token added later), up to 6 h
# 2. launch.sh (smoke + one runner per GPU, SRI calibration if no guard files)
# 3. judge-follow (one judge process, team rules) while the GPUs work
# 4. post.sh analyze (numbers only) -> /root/ALL_DONE
# 5. stops this instance 2 h later, or as soon as /root/FETCHED exists. On a failure: stops after 1 h.
# RESUME=1: runners already started; only steps 3-5.
# Progress: /root/main_logs/auto.status. Survives ssh disconnects (detached, no terminal).
set -uo pipefail
R=/root/DLM_safety_code
L=/root/main_logs
mkdir -p $L
S=$L/auto.status
say() { echo "$(date -u +%FT%TZ) $*" >> $S; }

stop_self() {
  say "stopping instance ($1)"
  cid=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_ID=//p')
  key=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_API_KEY=//p')
  python3 -m pip install -q vastai > /dev/null 2>&1
  vastai stop instance "$cid" --api-key "$key" > $L/stop.out 2>&1 || say "stop command failed (see stop.out)"
}

wait_then_stop() {        # $1 seconds of grace, $2 reason
  local t=0
  while [ $t -lt "$1" ] && [ ! -f /root/FETCHED ]; do sleep 60; t=$((t + 60)); done
  stop_self "$2"
  exit 0
}

say "auto start${RESUME:+ (resume after launch)}"
if [ "${RESUME:-0}" != 1 ]; then
# 1. setup
tries=0
while :; do
  if pgrep -f "bash /root/setup.sh" > /dev/null; then sleep 60; continue; fi
  grep -q "setup done" /root/setup.log 2>/dev/null && break
  tries=$((tries + 1))
  [ $tries -gt 36 ] && { say "FAIL setup (see /root/setup.log)"; wait_then_stop 3600 "setup failed"; }
  say "setup not done, rerun $tries in 10 min"
  sleep 600
  bash /root/setup.sh >> /root/setup.log 2>&1
done
say "setup done"

# 2. generation
cd $R
if ! bash scripts/vast/launch.sh > $L/launch.out 2>&1; then
  say "FAIL launch (see launch.out, smoke.log)"; wait_then_stop 3600 "launch failed"
fi
say "runners started: $(head -c 300 $L/plan.json | tr -d '\n ')"
fi
cd $R

# 3. judging alongside
bash scripts/vast/post.sh judge-follow > $L/judge_follow.out 2>&1 &
JP=$!

N=$(awk '{for (i = 1; i < NF; i++) if ($i == "gpus") print $(i + 1)}' $L/run.info)
until [ "$(grep -l '^DONE' $L/gpu*.status 2>/dev/null | wc -l)" -ge "$N" ]; do sleep 300; done
say "generation done: $(cat $L/gpu*.status | grep -c 'exit=0') ok, $(cat $L/gpu*.status | grep 'exit=' | grep -vc 'exit=0') failed"
wait $JP
say "judging done: $(tail -1 $L/post.status)"

# 4. numbers
bash scripts/vast/post.sh analyze >> $L/post.out 2>&1 || say "analyze had errors (see analyze.log, sri.log)"
touch /root/ALL_DONE
say "ALL_DONE"

# 5. stop after the grace period
wait_then_stop 7200 "finished"
