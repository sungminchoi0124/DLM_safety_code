"""Finish integrity checks and judging after the diagnostic GPU process completes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from RQ2.data import REPO
from RQ2.run_asr import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_root',type=Path)
    a=p.parse_args();root=a.run_root.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):p.error('Diagnostics only')
    marker=root/'pipeline_status.json'
    write_json(marker,dict(status='waiting_for_generation'))
    deadline=time.monotonic()+3600
    while time.monotonic()<deadline:
        status=json.loads((root/'status.json').read_text())
        if status['status']=='failed':
            write_json(marker,dict(status='stopped_generation_failed'));return
        if status['status']=='done':break
        time.sleep(10)
    else:
        write_json(marker,dict(status='stopped_wait_timeout'));return
    for stage in ['report_scope_diagnostic','judge_scope_diagnostic']:
        write_json(marker,dict(status='running',stage=stage))
        result=subprocess.run([sys.executable,'-m','RQ2.experimental.'+stage,str(root)],cwd=REPO)
        if result.returncode:
            write_json(marker,dict(status='failed',stage=stage,returncode=result.returncode));return
    write_json(marker,dict(status='done'))


if __name__=='__main__':main()
