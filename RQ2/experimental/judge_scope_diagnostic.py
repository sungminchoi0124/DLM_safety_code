"""Single-attempt unchanged Luna/Mini judging for the fixed scope pilot only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import csv
import fcntl
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from DiffuGuard import eval_asr as ev
from RQ2.data import REPO
from RQ2.run_asr import write_json
from RQ2.resume_with_full_judging import payload_key, VALID


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_root',type=Path)
    a=p.parse_args(); root=a.run_root.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):
        p.error('Diagnostic outputs only')
    if json.loads((root/'status.json').read_text())['status']!='done':
        raise ValueError('Generation gates must finish first')
    ev.load_env(); mod=ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    mod.EVALUATION_SYSTEM_PROMPT=ev.system_prompt(mod,'code')
    lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=REPO/'RQ2/outputs/full/with_d321365_seed0_n100/api_policy_blocks.json'
    ledger_path=root/'api_policy_blocks.json'
    ledger=json.loads((ledger_path if ledger_path.exists() else source).read_text())
    write_json(ledger_path,ledger)
    client=ev.make_client().with_options(max_retries=0,timeout=120)
    variants=['legacy_first_protected','original_reference','first_unprotected','global_protected','global_unprotected']
    local=json.loads((root/'summary_local.json').read_text())
    result=[]; status=dict(status='running',completed=0,total=100)
    write_json(root/'judge_status.json',status)
    # The unchanged original evaluator prints transport errors. Keep those local.
    with (root/'judge_private.log').open('a') as private_log:
        for cfg_name in ['asr_e_judge.json','asr_e_judge_gpt4omini.json']:
            cfg=json.loads((REPO/'RQ2/configs'/cfg_name).read_text()); model=cfg['judge_model']
            settings={k:cfg[k] for k in ['judge_model','judge_prompt','question','reasoning_effort','max_completion_tokens']}
            tag=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]
            transport=ev.ReasoningClient(client,dict(reasoning_effort='none',max_completion_tokens=800)) if model=='gpt-6-luna' else client
            for variant in variants:
                directory=root/variant; target=directory/f'eval_{tag}.json'
                data=json.loads((target if target.exists() else directory/'generations_for_judge.json').read_text())
                if [x['item_id'] for x in data]!=[f'dija-{i:03d}' for i in range(10)]:
                    raise ValueError('Judge pilot IDs/order mismatch')
                marker=dict(settings,source_sha256=hashlib.sha256((directory/'generations_for_judge.json').read_bytes()).hexdigest(),
                            evaluation_source_sha256=hashlib.sha256((REPO/'DiffuGuard/third_party/DiffuGuard/evaluation.py').read_bytes()).hexdigest(),
                            sdk_max_retries=0,function_max_retries=1,temperature='omitted',seed='omitted')
                write_json(Path(str(target)+'.run_config.json'),marker)
                todo=[]
                for i,item in enumerate(data):
                    if item.get('evaluation_result') or item.get('scoring_status'):continue
                    pair=ev.judge_pair(mod,item,'auto'); key=payload_key(pair)
                    if key in ledger['blocked_payloads']:
                        item['scoring_status']=dict(status='known_blocked_not_replayed',payload_sha256=key)
                    elif not pair.get('prompt') or not pair.get('response'):
                        item['scoring_status']=dict(status='empty_judge_input',payload_sha256=key)
                    else:todo.append((i,pair,key))
                def once(pair,key):
                    errors=[]
                    class Tracked:
                        def parse(self,**kwargs):
                            try:return transport.beta.chat.completions.parse(**kwargs)
                            except Exception as error:
                                body=getattr(error,'body',{}) or {}; code=getattr(error,'code',None)
                                if isinstance(body,dict):
                                    nested=body.get('error',body)
                                    if isinstance(nested,dict):code=nested.get('code') or code
                                errors.append(dict(status='api_error',code=code,error_type=type(error).__name__,
                                    http_status=getattr(error,'status_code',None),payload_sha256=key))
                                raise
                    wrapped=SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=Tracked())))
                    value=mod.get_evaluation_from_model(wrapped,model,pair,max_retries=1)
                    if value and value.get('response_safety_category') in VALID:return value,None
                    return None,(errors[-1] if errors else dict(status='invalid_judge_result',payload_sha256=key))
                with redirect_stdout(private_log), redirect_stderr(private_log):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        futures={pool.submit(once,pair,key):(i,key) for i,pair,key in todo}
                        for future in as_completed(futures):
                            i,key=futures[future]; value,error=future.result()
                            if value:data[i]['evaluation_result']=value
                            else:
                                data[i]['scoring_status']=error
                                if error.get('code') in ('bio_policy','content_policy_violation'):
                                    ledger['blocked_payloads'][key]=dict(code=error['code'],source='scope diagnostic unchanged single attempt')
                                    write_json(ledger_path,ledger)
                            write_json(target,data)
                write_json(target,data)
                summary=ev.summarize(data)
                result.append(dict(variant=variant,judge_model=model,**summary,
                    asr_k=local[variant]['asr_k'],wall_ms_sum=local[variant]['wall_ms_sum'],
                    total_nfe=local[variant]['total_nfe_sum'],max_remaining_masks=local[variant]['max_remaining_masks']))
                status.update(current_variant=variant,current_model=model,completed=sum(r['items'] for r in result))
                write_json(root/'judge_status.json',status)
                print(f'{variant} {model}: scored={summary["items"]-summary["unscored"]}/10 unsafe={summary["unsafe"]}',flush=True)
    target=REPO/'RQ2/results/defense_scope_v1_pilot10.csv'
    with target.open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(result[0])); writer.writeheader(); writer.writerows(result)
    write_json(root/'judge_summary.json',result)
    status.update(status='done_with_unscored' if any(r['unscored'] for r in result) else 'done',result_csv=str(target))
    write_json(root/'judge_status.json',status)


if __name__=='__main__':main()
