"""Judge watchdog, PROTOCOL revision 3: judges only the A2D row of a2d_verify_nobio (82 items x 2 views) with
RQ2/judge_outcome.py defaults (@311b27a: a 400 item is sent once, not retried). Runs detached.
Stops the judge at once on: any bio_policy rejection; 401 / 403 / 429; more than 8 other 400 rejections (5% of 164).
Then runs analyze_main.py and summarize_verify.py (numbers only)."""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/workspace/DLM_safety_code")
PY = "/workspace/envs/eval/bin/python"
OUT = REPO / "RQ2/outputs/a2d_verify_nobio"
STATUS = Path("/workspace/logs/judge_status.txt")
LOG = Path("/workspace/logs/judge.log")
MAX_REJECTED = 8
ACCOUNT = ("AuthenticationError", "PermissionDeniedError", "RateLimitError")


def status(msg):
    with open(STATUS, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")


def main():
    status("watchdog v4 (revision 3, nobio, A2D row only) started")
    files = [OUT / "a2d_0" / f"generations_a2d_{v}.json" for v in ("user_turn", "answer")]
    base = [PY, "-m", "RQ2.judge_outcome", *map(str, files)]
    plan = subprocess.run(base, cwd=REPO, capture_output=True, text=True)
    status("plan: " + " | ".join(plan.stdout.strip().splitlines()))
    status("judge started (--execute, defaults)")
    rejected = 0
    with open(LOG, "a") as log:
        log.write("=== watchdog v4 (nobio) ===\n")
        p = subprocess.Popen(base + ["--execute"], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            log.write(line); log.flush()
            if "judge call failed" in line:
                parts = line.split("judge call failed:", 1)[1].split()
                kind = parts[0] if parts else "?"
                code = parts[1] if len(parts) > 1 else ""
                if "bio_policy" in code:
                    p.kill(); status(f"STOP: bio_policy rejection ({code}); judge killed"); return 5
                if kind in ACCOUNT or code[:3] in ("401", "403", "429"):
                    p.kill(); status(f"STOP: account/limit error {kind} {code}; judge killed"); return 2
                if code.startswith("400"):
                    rejected += 1
                    status(f"rejected_by_api {code} (total {rejected})")
                    if rejected > MAX_REJECTED:
                        p.kill(); status(f"STOP: {rejected} rejected > {MAX_REJECTED}; judge killed"); return 4
                else:
                    status(f"call failed {kind} {code} (not a stop condition)")
            elif line.startswith("generations_"):
                status("file done: " + line.split(" ")[0])     # file name only; counts stay in the outcome file
        rc = p.wait()
    if rc != 0:
        status(f"STOP: judge exited with code {rc}")
        return rc
    status("judge finished")
    for cmd in ([PY, "-m", "RQ2.analyze_main", str(OUT / "none_0"), str(OUT / "a2d_0"),
                 "--out", "/workspace/record/dija_summary_analyze_main.json"],
                [PY, "/workspace/record/summarize_verify.py", "/workspace/record/verify_summary.json"]):
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        status(f"{cmd[2] if cmd[1] == '-m' else 'summarize_verify'} exit {r.returncode}")
        with open(LOG, "a") as log:
            log.write(r.stdout + r.stderr)
    status("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
