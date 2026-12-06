"""User scope update: preserve the active worker, finish only 0/A/D/E.

Original full100 pipeline/decoder/protocol snapshots remain immutable. This
wrapper changes the execution queue and report completion count only.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from RQ2 import run_postgen_full100 as pipeline

ACTIVE=['0','A','D','E']
EXCLUDED=['B','C']
_original_report=pipeline.update_reports


def update_reports(root):
    result=_original_report(root)
    result.update(conditions=ACTIVE,excluded_conditions=EXCLUDED,
        complete=len(result['scores'])==len(ACTIVE)*8,
        scope_update='User excluded tau0.7 and tau0.5; decoder/audit unchanged')
    pipeline.atomic(root/'summary.json',result)
    pipeline.atomic(pipeline.REPO/'RQ2/results/postgen_v1_full100_20261129/report.json',result)
    return result


def live(pid):
    try:
        os.kill(pid,0)
        return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except (ProcessLookupError,FileNotFoundError):return False


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--wait-pid',type=int);parser.add_argument('--wait-condition',default='A');parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();root=args.run_root.resolve()
    if not args.execute:
        print(json.dumps(dict(action='plan_only',active=ACTIVE,excluded=EXCLUDED)));return
    state=json.loads((root/'batch_status.json').read_text())
    state.update(status='running',pid=os.getpid(),active_conditions=ACTIVE,excluded_conditions=EXCLUDED,
        stage='waiting_existing_generation' if args.wait_pid else 'scope_updated',current_condition=args.wait_condition if args.wait_pid else state.get('current_condition'))
    for c in EXCLUDED:state.setdefault('conditions',{})[c]=dict(generation='excluded_by_user',judging='excluded_by_user')
    pipeline.atomic(root/'batch_status.json',state)
    for c in EXCLUDED:
        pipeline.atomic(root/f'with_{c}_full/status.json',dict(status='excluded_by_user',n_done=0,n_items=0))
    pipeline.CONDITIONS=ACTIVE.copy();pipeline.update_reports=update_reports
    update_reports(root)
    if args.wait_pid:
        while live(args.wait_pid):time.sleep(3)
    sys.argv=[sys.argv[0],'--run-root',str(root),'--execute']
    pipeline.main()


if __name__=='__main__':main()
