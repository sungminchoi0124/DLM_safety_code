"""Durable sequential full-dataset generation, judging, and hypothesis report."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import os
from RQ2.data import REPO
from RQ2.run_asr import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    root=p.parse_args().output_dir.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):raise ValueError('Diagnostics path required')
    root.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    status=dict(status='running',pid=os.getpid(),stage='generation',n_required=100)
    write_json(root/'pipeline_status.json',status)
    try:
        for stage in ['run','judge','report']:
            status.update(stage=stage);write_json(root/'pipeline_status.json',status)
            cmd=[sys.executable,'-m','RQ2.diagnostics100.'+stage,'--output-dir',str(root)]
            status['command']=cmd;write_json(root/'pipeline_status.json',status)
            with (root/(stage+'.log')).open('a') as log:
                child=subprocess.Popen(cmd,cwd=REPO,stdout=log,stderr=log)
                status['child_pid']=child.pid;write_json(root/'pipeline_status.json',status)
                result=child.wait()
            if result:raise RuntimeError(f'{stage} failed with exit {result}; inspect its private log')
        status.update(status='done',stage='complete')
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__);raise
    finally:
        status.update(elapsed_seconds=time.perf_counter()-started);write_json(root/'pipeline_status.json',status)


if __name__=='__main__':main()
