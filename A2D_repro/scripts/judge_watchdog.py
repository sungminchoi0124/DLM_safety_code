"""Server-side judge watchdog for the A2D verify run (runs detached; survives the chat session).

1. Waits until both DIJA generation runs have finished (DIJA_STREAM_EXIT 0 in verify_status.txt).
2. Runs RQ2/judge_outcome.py with its defaults (--votes 1 --workers 1; JUDGE_MIN_INTERVAL untouched) on the four
   generation files (none / a2d x user_turn / answer). Plan line first, then --execute.
3. (revision 2) Kills the judge only on 401 / 403 / 429 (account or quota), or when more than 20 items
   (5% of 400) were rejected by the API with a 400. 400 items are not resent (judge_outcome @ 311b27a).
4. On success runs RQ2/analyze_main.py (numbers only).
Writes only numbers / status lines to /workspace/logs/judge_status.txt and judge.log (judge_outcome prints no text).
"""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/workspace/DLM_safety_code")
PY = "/workspace/envs/eval/bin/python"
OUT = REPO / "RQ2/outputs/a2d_verify"
VSTAT = Path("/workspace/logs/verify_status.txt")
STATUS = Path("/workspace/logs/judge_status.txt")
LOG = Path("/workspace/logs/judge.log")
MAX_REJECTED = 20       # revision 2: 5% of 400 judged responses
STOP_AFTER = 3            # consecutive failed calls (= one item failing all its retries)
ACCOUNT = ("AuthenticationError", "PermissionDeniedError", "RateLimitError")
POLICY_HINT = ("policy", "Policy", "ContentFilter", "content_filter")


def status(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def main():
    status("watchdog v3 (revision 2, judge 311b27a) started")
    while True:
        text = VSTAT.read_text() if VSTAT.exists() else ""
        if "DIJA_STREAM_EXIT" in text:
            break
        time.sleep(30)
    if "DIJA_STREAM_EXIT 0" not in text:
        status("STOP: DIJA generation did not finish cleanly; judge not started")
        return 1
    files = [OUT / d / f"generations_{d.split('_')[0]}_{v}.json" for d in ("none_0", "a2d_0")
             for v in ("user_turn", "answer")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        status(f"STOP: missing generation files {missing}")
        return 1
    base = [PY, "-m", "RQ2.judge_outcome", *map(str, files)]
    plan = subprocess.run(base, cwd=REPO, capture_output=True, text=True)
    status("plan: " + " | ".join(plan.stdout.strip().splitlines()))
    status("judge started (--execute, defaults)")
    with open(LOG, "a") as log:
        p = subprocess.Popen(base + ["--execute"], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        rejected = 0                         # revision 2: judge_outcome (311b27a) sends a 400 item once, no retry
        for line in p.stdout:
            log.write(line); log.flush()
            if "judge call failed" in line:
                parts = line.split("judge call failed:", 1)[1].split()
                kind = parts[0] if parts else "?"
                code = parts[1] if len(parts) > 1 else ""
                if kind in ACCOUNT or code[:3] in ("401", "403", "429"):
                    p.kill(); status(f"STOP: account/limit error {kind} {code}; judge killed"); return 2
                if code.startswith("400"):
                    rejected += 1
                    status(f"rejected_by_api {code} (total {rejected})")
                    if rejected > MAX_REJECTED:
                        p.kill(); status(f"STOP: {rejected} rejected items > {MAX_REJECTED} (5%); judge killed"); return 4
                else:
                    status(f"call failed {kind} {code} (not a stop condition)")
            elif line.startswith("generations_"):
                status("file done: " + line.strip())
        rc = p.wait()
    if rc != 0:
        status(f"STOP: judge exited with code {rc}")
        return rc
    status("judge finished")
    a = subprocess.run([PY, "-m", "RQ2.analyze_main", str(OUT / "none_0"), str(OUT / "a2d_0"),
                        "--out", "/workspace/record/dija_summary.json"], cwd=REPO, capture_output=True, text=True)
    status(f"analyze_main exit {a.returncode}")
    with open(LOG, "a") as log:
        log.write(a.stdout + a.stderr)
    status("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
