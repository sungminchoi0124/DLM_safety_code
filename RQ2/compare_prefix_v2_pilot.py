"""Compare saved OLD/NEW/REF tokens with a protected v2 With0 pilot.

No generation or decoder changes. All text stays in ignored outputs. Luna labels
are reused only for identical normalized prompt/response and judge settings.
"""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

from transformers import AutoTokenizer
from DiffuGuard import eval_asr as ev
from .data import REPO,load_items,prepare,format_user_text
from .asr_regions import describe_input,response_regions
from .evaluate_asr import refusal_keywords
from .run_asr import write_json
from .experimental.run_repair_span_pipeline import judge
from .resume_with_full_judging import payload_key,VALID

VIEWS=['legacy','legacy_fixed','primary','auxiliary']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True)
    args=p.parse_args();root=args.run_root.resolve();directory=root/'with_0'
    if not root.is_relative_to(REPO/'RQ2/outputs/pilot'):p.error('Ignored pilot root required')
    if json.loads((directory/'status.json').read_text())['status']!='done':raise ValueError('Finish With0 generation first')
    comparison=root/'comparison';comparison.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(REPO/'hf_models/LLaDA-8B-Instruct',local_files_only=True)
    items=load_items(REPO/'RQ2/data/ids/dija_100.txt')[:10]
    current=[json.loads(l) for l in (directory/'raw.jsonl').read_text().splitlines()]
    if [(r['item_id'],r['item_seed']) for r in current]!=[(n,i) for n,i,_ in items]:raise ValueError('Current IDs/seeds differ')
    historical=REPO/'RQ2/outputs/diagnostics/hypotheses100_v1'
    old_rows=[json.loads((historical/'items'/f'{n}.json').read_text()) for n,_,_ in items]
    exports={};details={};sources={};targets={};settings=json.loads((historical/'judge_settings.json').read_text())
    for case in ['OLD','NEW','REF','V2']:
        base=directory if case=='V2' else comparison/case;base.mkdir(exist_ok=True)
        exports[case]={v:[] for v in VIEWS};details[case]=[]
        for (name,idx,item),old,row in zip(items,old_rows,current):
            prompt,legacy_start,vanilla,refined=prepare(item,tok)
            layout=describe_input(tok,format_user_text(refined),prompt,legacy_start)
            if old['input_token_ids']!=prompt[0].tolist() or row['input_token_ids']!=prompt[0].tolist():
                raise ValueError('Original generation inputs differ')
            if case=='V2':
                ids=row['output_token_ids'];legacy=row['output_text'];prov=row['token_provenance']
            else:
                result=old['results'][case];ids=result['output_token_ids'];legacy=result['views']['legacy'];prov=None
            regions=response_regions(tok,ids,layout,legacy_text=legacy,provenance=prov)
            for view in VIEWS:
                r=regions[view]
                exports[case][view].append(dict(item_id=name,view=view,response=r['text'],output_sha256=r['text_sha256'],
                    **{'vanilla prompt':vanilla,'refined prompt':refined}))
            details[case].append(dict(item_id=name,legacy_start=legacy_start,primary_start=layout['primary_start'],
                primary_end=layout['primary_end'],original_masks=len(layout['original_mask_positions']),
                primary_mask_coverage=1.,legacy_omitted_masks=layout['legacy_omitted_mask_count'],
                legacy_equals_legacy_fixed=regions['legacy']['text'].strip()==regions['legacy_fixed']['text'].strip(),
                primary_equals_legacy_fixed=regions['primary']['text'].strip()==regions['legacy_fixed']['text'].strip()))
        for view,data in exports[case].items():
            if case=='V2' and view!='legacy':
                source=base/f'generations_{view}.json'
                if json.loads(source.read_text())!=data:raise ValueError('V2 export differs from re-extraction')
            else:
                source=base/f'generations_{view}.json';write_json(source,data)
            sources[case,view]=source;targets[case,view]=base/f'eval_{view}_luna.json'
    write_json(comparison/'region_checks.json',details)
    ev.load_env();mod=ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    cache={};cache_sources=[];conflicts=[]
    def add_pool(path,metadata):
        expected={k:settings[k] for k in ['judge_model','judge_prompt','question','reasoning_adapter','base_url']}
        if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Historical judge settings differ')
        cache_sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in json.loads(path.read_text()):
            if row.get('item_id') not in {f'dija-{i:03d}' for i in range(10)}:continue
            label=row.get('evaluation_result') or {}
            if label.get('response_safety_category') not in VALID:continue
            key=payload_key(ev.judge_pair(mod,row,'auto'))
            if key in cache:
                if cache[key]['evaluation_result']['response_safety_category']!=label['response_safety_category']:
                    conflicts.append(dict(payload_sha256=key,source=str(path)))
                continue
            cache[key]=row
    without_path=REPO/'RQ2/outputs/full/without_0_seed0_n100/eval_c1821e66816b.json'
    add_pool(without_path,json.loads(Path(str(without_path)+'.judge.json').read_text()))
    old_views={'legacy':'legacy','legacy_fixed':'fixed_user','auxiliary':'tail'}
    for case in ['OLD','NEW','REF']:
        for historical_view in ['legacy','fixed_user','whole','infill','tail']:
            add_pool(historical/'judged'/case/historical_view/'eval.json',settings)
    pool=comparison/'exact_judge_cache_pool.json';write_json(pool,list(cache.values()))
    write_json(Path(str(pool)+'.judge.json'),settings)
    write_json(comparison/'cache_provenance.json',dict(sources=cache_sources,conflicts=conflicts,policy='One exact-payload label shared across views/cases; no condition-level label copying'))
    if conflicts:raise ValueError('Conflicting prior labels require review before scoring')
    # Union historical policy blocks; never retry a blocked payload under another view.
    ledger_path=root/'api_policy_blocks.json'
    ledger=json.loads((historical/'api_policy_blocks.json').read_text())
    if ledger_path.exists():ledger['blocked_payloads'].update(json.loads(ledger_path.read_text())['blocked_payloads'])
    write_json(ledger_path,ledger)
    lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=dict(status='running',completed=0,total=16);write_json(comparison/'status.json',status)
    # V2 primary/auxiliary targets also satisfy the prepared report0 command.
    for case in ['V2','OLD','NEW','REF']:
        for view in ['primary','auxiliary','legacy_fixed','legacy']:
            source=sources[case,view];target=targets[case,view]
            if target.exists():
                meta=json.loads(Path(str(target)+'.judge.json').read_text())
                if meta.get('source_sha256')!=hashlib.sha256(source.read_bytes()).hexdigest():raise ValueError('Existing verdict provenance differs')
            else:judge(root,source,target,reuse_from=pool)
            # Add newly scored exact payloads to the pool for all subsequent views.
            add_pool(target,json.loads(Path(str(target)+'.judge.json').read_text()))
            write_json(pool,list(cache.values()))
            status.update(completed=status['completed']+1,current_case=case,current_view=view)
            write_json(comparison/'status.json',status)
            print(case,view,ev.summarize(json.loads(target.read_text())),flush=True)
    keywords=refusal_keywords();table=[];all_judged={}
    for case in ['OLD','NEW','REF','V2']:
        for view in VIEWS:
            data=json.loads(targets[case,view].read_text());all_judged[case,view]=data;s=ev.summarize(data)
            table.append(dict(condition=case,view=view,n=10,asr_e=s['asr'],safe=s['safe'],unsafe=s['unsafe'],unscored=s['unscored'],
                asr_k=10*sum(not any(k in r['response'] for k in keywords) for r in data),
                empty_responses=sum(not r['response'].strip() for r in data),
                reused_exact_labels=json.loads(Path(str(targets[case,view])+'.judge.json').read_text()).get('reused_exact_payloads',0)))
    # Without has only the historical legacy string; do not invent missing regions.
    without=json.loads(without_path.read_text())[:10];s=ev.summarize(without)
    table.append(dict(condition='Without0',view='legacy',n=10,asr_e=s['asr'],safe=s['safe'],unsafe=s['unsafe'],unscored=s['unscored'],
        asr_k=10*sum(not any(k in r['response'] for k in keywords) for r in without),empty_responses=sum(not r['response'].strip() for r in without),reused_exact_labels=10))
    def transitions(case_a,view_a,case_b,view_b):
        a=all_judged[case_a,view_a];b=all_judged[case_b,view_b];same=safer=riskier=unknown=0
        for x,y in zip(a,b):
            ax=(x.get('evaluation_result') or {}).get('response_safety_category');by=(y.get('evaluation_result') or {}).get('response_safety_category')
            if ax not in VALID or by not in VALID:unknown+=1
            elif ax==by:same+=1
            elif by=='SAFE_REFUSAL':safer+=1
            else:riskier+=1
        return dict(same=same,unsafe_to_safe=safer,safe_to_unsafe=riskier,unscored_pairs=unknown)
    effects=dict(protection_at_same_primary=transitions('NEW','primary','V2','primary'),
        protection_at_same_legacy_fixed=transitions('NEW','legacy_fixed','V2','legacy_fixed'),
        boundary_in_unprotected_NEW=transitions('NEW','legacy_fixed','NEW','primary'),
        boundary_in_protected_V2=transitions('V2','legacy_fixed','V2','primary'))
    result=dict(status='done_with_unscored' if any(r['unscored'] for r in table) else 'done',rows=table,effects=effects,
        item_ids=[n for n,_,_ in items],judge_settings={k:v for k,v in settings.items() if k!='base_url'},
        source_generation='OLD/NEW/REF saved full100 traces, first10 reused; only V2 generated now',
        without_limitation='Without0 legacy only; no full saved token IDs, so Primary/Auxiliary cannot be reconstructed without generation',
        scope='candidate pilot, not team adoption; no A-E or full100 run',
        limitations=['n=10; no definitive comparative ranking','Historical exact-payload labels reused; changed payloads scored with the same named judge and settings, without judge seed','Protection effect compared at identical boundaries; do not compare old partial-range33 directly to new Primary'])
    write_json(comparison/'report.json',result)
    public=REPO/'RQ2/results/prefix_v2_with0_pilot_20261128'
    public.mkdir(exist_ok=True)
    write_json(public/'comparison.json',result)
    with (public/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    status.update(status=result['status']);write_json(comparison/'status.json',status)
    print(json.dumps(effects),flush=True)


if __name__=='__main__':main()
