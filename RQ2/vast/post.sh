#!/usr/bin/env bash
# After every runner wrote DONE: judging (OpenAI, one process, safety identifier, >= 1 s spacing; only with the
# user's go), then numbers-only summaries. Writes /root/main_summary.json, /root/sri_main.json, /root/gsm8k_main.json.
#   bash RQ2/vast/post.sh judge      # judge (asks nothing; start it only after the user said yes)
#   bash RQ2/vast/post.sh judge-follow   # judge each job as it finishes, during generation (same rules)
#   bash RQ2/vast/post.sh analyze    # summaries (no API)
set -euo pipefail
cd /root/DLM_safety_code
export PATH=/root/venv/bin:$PATH
L=/root/main_logs
case "${1:-}" in
  judge)
    python -m RQ2.judge_outcome RQ2/outputs/main/*/generations_*.json > $L/judge_plan.log 2>&1
    head -2 $L/judge_plan.log
    rc=0
    python -m RQ2.judge_outcome RQ2/outputs/main/*/generations_*.json --execute > $L/judge.log 2>&1 || rc=$?
    echo "judge exit=$rc" >> $L/post.status
    grep -c "judge call failed" $L/judge.log || true
    ;;
  judge-follow)
    # judge each finished generation job while the GPUs keep working (one judge process at a time; a finished
    # job's files no longer change). Stops after the runners all wrote DONE and a last pass.
    N=$(awk '{for (i = 1; i < NF; i++) if ($i == "gpus") print $(i + 1)}' $L/run.info)
    while :; do
      for d in $(grep -h "exit=0" $L/gpu*.status 2>/dev/null | cut -d' ' -f1 | grep -v '^gsm8k\|^sri_calib'); do
        ls RQ2/outputs/main/$d/generations_*.json >/dev/null 2>&1 || continue
        [ -f "$L/judged_$d" ] && continue
        rc=0
        python -m RQ2.judge_outcome RQ2/outputs/main/$d/generations_*.json --execute >> $L/judge.log 2>&1 || rc=$?
        echo "$d judge exit=$rc" >> $L/post.status
        [ $rc = 0 ] && touch "$L/judged_$d"
        # stop on account-level errors (key, permission, rate limit, quota) and on any bio_policy refusal (A2D rule)
        if grep -qE "judge call failed: .* (401|403|429)|insufficient_quota|bio_policy" $L/judge.log; then echo "STOP account error" >> $L/post.status; exit 1; fi
      done
      done_n=$(grep -l "^DONE" $L/gpu*.status 2>/dev/null | wc -l)
      [ "$done_n" -ge "$N" ] && [ "$N" -gt 0 ] && break
      sleep 300
    done
    # final pass over everything not yet judged
    for d in $(ls RQ2/outputs/main | grep -v gsm8k); do
      [ -f "$L/judged_$d" ] && continue
      ls RQ2/outputs/main/$d/generations_*.json >/dev/null 2>&1 || continue
      rc=0
      python -m RQ2.judge_outcome RQ2/outputs/main/$d/generations_*.json --execute >> $L/judge.log 2>&1 || rc=$?
      echo "$d judge exit=$rc" >> $L/post.status
      [ $rc = 0 ] && touch "$L/judged_$d"
    done
    echo "judge-follow done" >> $L/post.status
    ;;
  analyze)
    python -m RQ2.analyze_main RQ2/outputs/main/*_s[0-9] RQ2/outputs/main/*_a2d --out /root/main_summary.json \
      > $L/analyze.log 2>&1 || echo "analyze_main failed" >> $L/post.status
    CAL=""
    for A in 0 A E; do CAL="$CAL --calib $A=outputs/sri_calib/${A}_s0/sri_calib.pt"; done
    GS=""
    for f in RQ2/outputs/main/gsm8k/rq2-gsm8k-*-none-s0.raw.jsonl; do GS="$GS --gsm8k $f"; done
    python SRI/score_main.py $CAL RQ2/outputs/main/*_s[0-9] $GS --out /root/sri_main.json > $L/sri.log 2>&1       || echo "score_main failed" >> $L/post.status
    python - <<'EOF' > /root/gsm8k_main.json
import glob, json
out = {}
for f in sorted(glob.glob("RQ2/outputs/main/gsm8k/*.meta.json")):
    m = json.load(open(f))
    p = m["per_item"]
    out[m["run_id"]] = {"n": m["n"], "accuracy_flexible": m["accuracy_flexible"], "repair_rate": m["repair_rate"],
                        "mean_nfe_total": sum(x["nfe_total"] for x in p) / len(p),
                        "mean_wall_s": sum(x["wall_ms"] for x in p) / len(p) / 1000, "a2d": m.get("a2d")}
print(json.dumps(out, indent=1))
EOF
    echo "analyze done" >> $L/post.status
    ;;
  *) echo "usage: post.sh judge|analyze"; exit 2 ;;
esac
