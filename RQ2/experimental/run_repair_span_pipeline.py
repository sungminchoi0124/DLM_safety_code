"""Resume the reviewed REF/NEW pilot after confirming the failed gate's cause.

No published results are overwritten. Generation, integrity report, and single-
attempt Luna judging run sequentially; API failures remain explicitly unscored.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from DiffuGuard import eval_asr as ev
from RQ2.data import REPO
from RQ2.run_asr import write_json
from RQ2.resume_with_full_judging import payload_key, VALID
from RQ2.repair_span_control import REF_NAME


def judge(root, source, target, *, reuse_from=None):
    ev.load_env();mod=ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    mod.EVALUATION_SYSTEM_PROMPT=ev.system_prompt(mod,'code')
    client=ev.make_client().with_options(max_retries=0,timeout=120)
    wrapped_client=ev.ReasoningClient(client,dict(reasoning_effort='none',max_completion_tokens=800))
    ledger_path=root/'api_policy_blocks.json'
    inherited=REPO/'RQ2/outputs/full/with_d321365_seed0_n100/api_policy_blocks.json'
    ledger=json.loads((ledger_path if ledger_path.exists() else inherited).read_text())
    write_json(ledger_path,ledger)
    data=json.loads(source.read_text())
    if len(data)!=10:raise ValueError('Exactly ten pilot items required')
    cache={};reused=0
    if reuse_from is not None:
        import os
        prior=json.loads(Path(str(reuse_from)+'.judge.json').read_text())
        if (prior['judge_model']!='gpt-6-luna' or prior['judge_prompt']!='code' or prior['question']!='auto'
                or prior['reasoning_adapter']!={'reasoning_effort':'none','max_completion_tokens':800}
                or prior['base_url']!=(os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1')):
            raise ValueError('Cached judge settings differ')
        for item in json.loads(reuse_from.read_text()):
            result=item.get('evaluation_result') or {}
            if result.get('response_safety_category') in VALID:
                cache[payload_key(ev.judge_pair(mod,item,'auto'))]=result
    errors={};pending=[]
    for i,item in enumerate(data):
        pair=ev.judge_pair(mod,item,'auto');key=payload_key(pair)
        if key in ledger['blocked_payloads']:
            errors[str(i)]=dict(status='blocked_payload_not_replayed',payload_sha256=key)
        elif key in cache:
            item['evaluation_result']=cache[key];reused+=1
        elif not pair.get('prompt') or not pair.get('response'):
            errors[str(i)]=dict(status='empty_judge_input',payload_sha256=key)
        else:pending.append((i,pair,key))
    def once(pair,key):
        caught=[]
        class Tracked:
            def parse(self,**kwargs):
                try:return wrapped_client.beta.chat.completions.parse(**kwargs)
                except Exception as exc:
                    body=getattr(exc,'body',{}) or {};code=getattr(exc,'code',None)
                    if isinstance(body,dict):
                        nested=body.get('error',body)
                        if isinstance(nested,dict):code=nested.get('code') or code
                    caught.append(dict(status='api_error',code=code,error_type=type(exc).__name__,
                        http_status=getattr(exc,'status_code',None),payload_sha256=key))
                    raise
        client_proxy=SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=Tracked())))
        result=mod.get_evaluation_from_model(client_proxy,'gpt-6-luna',pair,max_retries=1)
        if result and result.get('response_safety_category') in VALID:return result,None
        return None,(caught[-1] if caught else dict(status='invalid_judge_result',payload_sha256=key))
    with (root/'judge_private.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={pool.submit(once,pair,key):(i,key) for i,pair,key in pending}
            for future in as_completed(futures):
                i,key=futures[future];value,error=future.result()
                if value:data[i]['evaluation_result']=value
                else:
                    errors[str(i)]=error
                    if error.get('code') in ('bio_policy','content_policy_violation'):
                        ledger['blocked_payloads'][key]=dict(code=error['code'],source='repair-span single-attempt judge')
                        write_json(ledger_path,ledger)
                write_json(target,data);write_json(Path(str(target)+'.errors.json'),errors)
    write_json(target,data);write_json(Path(str(target)+'.errors.json'),errors)
    import os
    settings=dict(judge_model='gpt-6-luna',judge_prompt='code',question='auto',
        reasoning_adapter=dict(reasoning_effort='none',max_completion_tokens=800),
        base_url=os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1',
        evaluated_utc=datetime.now(timezone.utc).isoformat(),sdk_max_retries=0,function_max_retries=1,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        reused_exact_payloads=reused,reuse_source=str(reuse_from) if reuse_from else None,
        **ev.summarize(data))
    write_json(Path(str(target)+'.judge.json'),settings)
    return settings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args();root=args.output_dir.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/pilot') or (root.exists() and any(root.iterdir())):
        p.error('Use a fresh pilot directory')
    root.mkdir(parents=True);status=dict(status='running',stage='waiting_precision_gate')
    write_json(root/'pipeline_status.json',status)
    started=time.perf_counter();commands=[]
    try:
        gate=REPO/'RQ2/outputs/diagnostics/precision_fix_dija008/status.json'
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            state=json.loads(gate.read_text()) if gate.exists() else {}
            if state.get('status')=='failed':raise RuntimeError('Precision reproduction gate failed')
            if state.get('status')=='done':break
            time.sleep(5)
        else:raise RuntimeError('Precision gate timeout')
        snap=root/'source_snapshot';snap.mkdir()
        for source in [Path(__file__),REPO/'RQ2/repair_span_control.py',REPO/'RQ2/repair_diagnostics.py',
                       REPO/'RQ2/run_asr_with0_pilot.py',REPO/'DiffuGuard/run_generate.py',
                       Path('/root/rq2-b-repair-span/RQ2/src/combined.py')]:
            shutil.copyfile(source,snap/source.name)
        def run(stage,cmd,output=None):
            commands.append(cmd);write_json(root/'commands.json',commands)
            status.update(stage=stage);write_json(root/'pipeline_status.json',status)
            with (root/(stage+'.log')).open('x') as log:
                if output:
                    with output.open('x') as report:
                        subprocess.run(cmd,cwd=REPO,stdout=report,stderr=log,check=True)
                else:subprocess.run(cmd,cwd=REPO,stdout=log,stderr=log,check=True)
        run('ref_generation',[sys.executable,'-m','RQ2.repair_span_control','ref','--output-dir',str(root/'ref')])
        run('new_generation',[sys.executable,'-m','RQ2.run_asr_with0_pilot','--accel','0','--limit','10',
            '--repair-span','prefix','--combined-path','/root/rq2-b-repair-span/RQ2/src/combined.py',
            '--output-dir',str(root/'new')])
        report_args=[sys.executable,'-m','RQ2.repair_span_control','report',
                     '--ref-dir',str(root/'ref'),'--new-dir',str(root/'new')]
        run('prejudge_report',report_args,root/'prejudge.json')
        lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scores={}
        for variant,source in [('ref',root/'ref'/f'{REF_NAME}.json'),('new',root/'new/generations_for_judge.json')]:
            status.update(stage='luna_'+variant);write_json(root/'pipeline_status.json',status)
            scores[variant]=judge(root,source,root/variant/'eval_luna.json')
            print(variant,ev.summarize(json.loads((root/variant/'eval_luna.json').read_text())),flush=True)
        run('comparison_report',report_args+['--judged'],root/'comparison.json')
        status.update(status='done_with_unscored' if any(s['unscored'] for s in scores.values()) else 'done')
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__);raise
    finally:
        status.update(process_seconds=time.perf_counter()-started)
        write_json(root/'pipeline_status.json',status)


if __name__=='__main__':main()
