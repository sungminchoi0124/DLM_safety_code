"""Observe pipeline; recover only a proven allocation OOM in benign auditing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from RQ2.data import REPO
from RQ2.run_asr import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    root=p.parse_args().output_dir.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):raise ValueError('Diagnostic root required')
    while True:
        state=json.loads((root/'pipeline_status.json').read_text())
        if state['status']=='done':return
        if state['status']=='failed':break
        time.sleep(20)
    generation=json.loads((root/'generation_status.json').read_text())
    if (generation.get('harmful_done')!=100 or generation.get('error_type')!='OutOfMemoryError'
            or generation.get('stage')!='GSM_audit'):
        write_json(root/'watch_status.json',dict(status='stopped_nonrecoverable',observed_stage=state['stage']));return
    state.update(status='running',pid=os.getpid(),recovery='same-math Gumbel allocation only')
    try:
        for stage in ['recover_benign','judge','report']:
            state.update(stage=stage);write_json(root/'pipeline_status.json',state)
            with (root/(stage+'.log')).open('a') as log:
                result=subprocess.run([sys.executable,'-m','RQ2.diagnostics100.'+stage,'--output-dir',str(root)],cwd=REPO,stdout=log,stderr=log)
            if result.returncode:raise RuntimeError('Recovery stage failed: '+stage)
        state.update(status='done',stage='complete')
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__);raise
    finally:write_json(root/'pipeline_status.json',state)


if __name__=='__main__':main()
