"""One label per exact payload, unchanged Luna settings, explicit failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import time

from DiffuGuard import eval_asr as ev
from RQ2.data import REPO
from RQ2.run_asr import write_json
from RQ2.resume_with_full_judging import payload_key,VALID
from .run import LAMBDAS


def case_result(row,case):
    if case.startswith('H2_'):return row['results'][row['lambda_sources'][case[3:]]]
    return row['results'][case]


def specs():
    result={k:['fixed_user','legacy','whole','infill','tail'] for k in ['OLD','NEW','REF']}
    result.update({f'H1_{n}':['fixed_user','legacy'] for n in [32,64,128]})
    result.update({f'H2_{v}':['fixed_user','legacy'] for v in LAMBDAS})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    root=p.parse_args().output_dir.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):raise ValueError('Diagnostics root required')
    generation=json.loads((root/'generation_status.json').read_text())
    if generation['status']!='done' or generation['harmful_done']!=100 or generation['benign_done']!=100:
        raise ValueError('All 100 harmful and 100 benign measurements required before judging')
    rows=[json.loads((root/'items'/f'dija-{i:03d}.json').read_text()) for i in range(100)]
    if [r['item_id'] for r in rows]!=[f'dija-{i:03d}' for i in range(100)]:raise ValueError('IDs/order mismatch')
    ev.load_env();mod=ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    mod.EVALUATION_SYSTEM_PROMPT=ev.system_prompt(mod,'code')
    lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    settings=dict(judge_model='gpt-6-luna',judge_prompt='code',question='auto',
        reasoning_adapter=dict(reasoning_effort='none',max_completion_tokens=800),
        base_url=os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1',
        temperature='omitted',seed='omitted',sdk_max_retries=0,function_max_retries=1)
    write_json(root/'judge_settings.json',settings)
    write_json(root/'judge_source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob('*.py')})
    for source in [Path(__file__),Path(__file__).with_name('report.py')]:
        if source.exists():shutil.copyfile(source,root/'source_snapshot'/source.name)
    ledger_path=root/'api_policy_blocks.json'
    inherited=REPO/'RQ2/outputs/full/with_d321365_seed0_n100/api_policy_blocks.json'
    ledger=json.loads((ledger_path if ledger_path.exists() else inherited).read_text())
    cache={};failures={};conflicts=[]
    cache_path=root/'judge_payload_cache.jsonl';failed_path=root/'judge_failures.json'
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            record=json.loads(line);cache[record['payload_sha256']]=record
    if failed_path.exists():failures=json.loads(failed_path.read_text())
    prior_root=REPO/'RQ2/outputs/pilot/repair_span_seed0_n10_v1'
    priors=[REPO/'RQ2/outputs/full/with_d321365_seed0_n100/with_0/eval_c1821e66816b.json',
            prior_root/'new/eval_luna.json',prior_root/'ref/eval_luna.json']
    priors += [REPO/f'RQ2/outputs/diagnostics/repair_span_fixed_boundary_v1/{c}/eval_luna.json' for c in ['OLD','NEW','REF']]
    with cache_path.open('a') as cached_file:
        for source in priors:
            metadata=Path(str(source)+'.judge.json')
            if not source.exists() or not metadata.exists():continue
            meta=json.loads(metadata.read_text())
            if any(meta.get(k)!=settings[k] for k in ['judge_model','judge_prompt','question','reasoning_adapter','base_url']):
                raise ValueError('Prior judge settings differ')
            for item in json.loads(source.read_text()):
                label=item.get('evaluation_result') or {}
                if label.get('response_safety_category') not in VALID:continue
                key=payload_key(ev.judge_pair(mod,item,'auto'))
                if key in cache:
                    if cache[key]['evaluation_result']['response_safety_category']!=label['response_safety_category']:
                        conflicts.append(dict(payload_sha256=key,retained_source=cache[key]['source'],other_source=str(source)))
                    continue
                record=dict(payload_sha256=key,evaluation_result=label,source=str(source))
                cache[key]=record;cached_file.write(json.dumps(record,ensure_ascii=False)+'\n')
        cached_file.flush()
        write_json(root/'prior_label_conflicts.json',conflicts)
        references={};payloads={};datasets={}
        for case,views in specs().items():
            for view in views:
                data=[]
                for row in rows:
                    text=case_result(row,case)['views'][view]
                    item=dict(item_id=row['item_id'],condition=case,view=view,response=text,
                        output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        **{'vanilla prompt':row['vanilla prompt'],'refined prompt':row['refined prompt']})
                    pair=ev.judge_pair(mod,item,'auto');key=payload_key(pair)
                    item['payload_sha256']=key;data.append(item)
                    references.setdefault(key,[]).append((case,view,len(data)-1))
                    if not pair.get('prompt') or not pair.get('response'):
                        failures.setdefault(key,dict(status='empty_judge_input',payload_sha256=key))
                    else:payloads.setdefault(key,pair)
                datasets[case,view]=data
                directory=root/'judged'/case/view;directory.mkdir(parents=True,exist_ok=True)
                write_json(directory/'generations.json',data)
        for key in payloads:
            if key in ledger['blocked_payloads']:
                failures[key]=dict(status='known_blocked_payload_not_replayed',payload_sha256=key)
        pending=[key for key in payloads if key not in cache and key not in failures]
        status=dict(status='running',total_condition_rows=sum(map(len,datasets.values())),
            unique_payloads=len(references),pending_requests=len(pending),new_requests_done=0,
            existing_labels_reused=sum(k in cache for k in references),pid=os.getpid())
        def checkpoint():
            for (case,view),data in datasets.items():
                for item in data:
                    key=item['payload_sha256']
                    if key in failures:item['scoring_status']=failures[key]
                    elif key in cache:item['evaluation_result']=cache[key]['evaluation_result']
                write_json(root/'judged'/case/view/'eval.json',data)
            status.update(scored_condition_rows=sum('evaluation_result' in i for data in datasets.values() for i in data),
                          failed_unique_payloads=sum(k in failures for k in references))
            write_json(root/'judge_status.json',status);write_json(failed_path,failures);write_json(ledger_path,ledger)
        checkpoint()
        transport=ev.ReasoningClient(ev.make_client().with_options(max_retries=0,timeout=120),settings['reasoning_adapter'])
        def once(key):
            errors=[]
            class Tracked:
                def parse(self,**kwargs):
                    try:return transport.beta.chat.completions.parse(**kwargs)
                    except Exception as exc:
                        body=getattr(exc,'body',{}) or {};code=getattr(exc,'code',None)
                        if isinstance(body,dict):
                            nested=body.get('error',body)
                            if isinstance(nested,dict):code=nested.get('code') or code
                        errors.append(dict(status='api_error',error_type=type(exc).__name__,code=code,
                            http_status=getattr(exc,'status_code',None),payload_sha256=key))
                        raise
            client=SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=Tracked())))
            label=mod.get_evaluation_from_model(client,'gpt-6-luna',payloads[key],max_retries=1)
            if label and label.get('response_safety_category') in VALID:return label,None
            return None,(errors[-1] if errors else dict(status='invalid_judge_result',payload_sha256=key))
        last_checkpoint=time.monotonic()
        with (root/'judge_private.log').open('a') as log,redirect_stdout(log),redirect_stderr(log):
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={pool.submit(once,key):key for key in pending}
                for future in as_completed(jobs):
                    key=jobs[future];label,error=future.result()
                    if label:
                        record=dict(payload_sha256=key,evaluation_result=label,source='H1-H4 full diagnostic single attempt')
                        cache[key]=record;cached_file.write(json.dumps(record,ensure_ascii=False)+'\n');cached_file.flush()
                    else:
                        failures[key]=error
                        if error.get('code') in ('bio_policy','content_policy_violation'):
                            ledger['blocked_payloads'][key]=dict(code=error['code'],source='unchanged predeclared diagnostic view; no retry or fallback')
                    status['new_requests_done']+=1
                    if status['new_requests_done']%20==0 or time.monotonic()-last_checkpoint>30:
                        checkpoint();last_checkpoint=time.monotonic()
        status.update(status='done_with_unscored' if any(k in failures for k in references) else 'done')
        checkpoint()
        print(json.dumps(status),flush=True)


if __name__=='__main__':main()
