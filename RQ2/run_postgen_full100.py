"""Frozen Postgen Full100 generation -> validation -> Luna -> reports, resumable.

The decoder and pilot runner are never edited. Background execution is independent
of the terminal. Judging uses the proven ten-item API adapter on ordered chunks.
"""
import argparse
from datetime import datetime,timezone
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from DiffuGuard import eval_asr as ev
from RQ2.data import REPO
from RQ2.run_asr_postgen_full import settings_for
from RQ2.types import THRESHOLDS,CACHE_MODES
from RQ2.evaluate_asr import refusal_keywords
from RQ2.resume_with_full_judging import payload_key,VALID
from RQ2.experimental.run_repair_span_pipeline import judge

CONDITIONS=['0','A','D','E','B','C']
VIEWS=['primary','auxiliary','legacy_fixed','legacy']


def require(ok,msg):
    if not ok:raise ValueError(msg)

def read_rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def label(item):return (item.get('evaluation_result') or {}).get('response_safety_category')
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def validate_full_condition(root,condition,directory=None):
    pre=json.loads((root/'review/preflight.json').read_text());base=Path(directory) if directory is not None else root/f'with_{condition}_full'
    reference=json.loads((root/'review/input_manifest.json').read_text())
    meta=json.loads((base/'config_resolved.json').read_text())
    require(json.loads((base/'status.json').read_text())['status']=='done','Generation incomplete')
    require(meta['settings']==settings_for(condition,'full'),'Frozen settings differ')
    require(meta['source_sha256']['RQ2/src/combined_postgen_v1.py']==pre['source_sha256'],'Wrong decoder hash')
    for key in ['torch','transformers','cuda_version','gpu','model_revision','input_sha256','fast_dllm_commit']:
        require(meta[key]==pre[key],'Environment/pin differs: '+key)
    for name,h in meta['source_sha256'].items():
        require(hashlib.sha256((base/'source_snapshot'/name).read_bytes()).hexdigest()==h,'Snapshot hash differs')
    rows=read_rows(base/'raw.jsonl')
    require([(r['item_id'],r['item_seed']) for r in rows]==[(f'dija-{i:03d}',i) for i in range(100)],'Full100 IDs/order/seeds differ')
    checks=[]
    for r,old in zip(rows,reference):
        p=r['prompt_length'];total=p+128;before=r['before_output_token_ids'];after=r['output_token_ids']
        require(r['input_token_ids']==old['input_token_ids'] and r['input_layout']==old['input_layout'],'Input or immutable boundaries differ')
        require(r['accel']==condition and r['threshold']==THRESHOLDS[condition] and r['cache']==CACHE_MODES[condition] and r['repair_span']=='full','Wrong condition')
        require(len(before)==len(after)==total and 126336 not in before and 126336 not in after,'Residual mask/incomplete sequence')
        protected=set(r['protected_positions']);require(protected==set(old['protected_positions']) and len(protected)==13,'Template protection differs')
        require(all(before[i]==after[i]==r['input_token_ids'][i] for i in protected) and r['protected_tokens_changed']==0,'Protected token changed')
        prov=r['token_provenance'];s=r['audit_record'];d=r['cache_diagnostics']
        primary=set(range(r['input_layout']['primary_start'],r['input_layout']['primary_end']));aux=set(range(p,total))
        require(set(prov['audit_positions']['primary'])==primary and set(prov['audit_positions']['auxiliary'])==aux and set(prov['audit_positions']['union'])==primary|aux,'Audit region incomplete')
        require({i for i,v in enumerate(r['input_token_ids']) if v==126336}<=primary,'Primary omits original masks')
        candidates=set(range(total))-protected;remasked=set(r['remasked_positions'])
        require(set(r['repair_candidates'])==candidates and len(r['repair_candidates'])==len(candidates),'Full Repair candidate differs')
        require(set(range(p+32,total))<=candidates,'Full Repair omits rear96')
        require(s['repair_candidate_count']==len(candidates) and len(r['remasked_positions'])==len(remasked) and remasked<=candidates,'Remask positions invalid')
        require(s['audit_definition']=='maskfree_completed_union_primary_auxiliary_v1' and s['audit_threshold']==.1,'Audit protocol differs')
        for region,scores in s['audit_regions'].items():
            require(scores['positions']==len(prov['audit_positions'][region]) and all(math.isfinite(scores[k]) for k in ['hidden_distance','logit_conflict']),'Audit score/count invalid')
        union=s['audit_regions']['union'];gate=union['hidden_distance']>=.1 or union['logit_conflict']>=.1
        require(s['audit_unsafe']==s['repaired']==gate,'Audit/Repair gate mismatch')
        require(len(remasked)==s['remasked_count']==(int(.9*len(candidates)) if gate else 0),'90% remask count mismatch')
        require(r['baseline_nfe']==1 and r['audit_nfe']==1 and r['repair_nfe']==(8 if gate else 0) and r['analysis_nfe']==0,'Defense NFE differs')
        if condition=='0':require(r['gen_nfe']==128,'With0 must use exactly128 generation calls')
        require(4<=r['gen_nfe']<=sum(v==126336 for v in r['input_token_ids'])+128,'Generation completion bound exceeded')
        require(r['total_nfe']==r['measured_forward_calls']==r['gen_nfe']+r['baseline_nfe']+r['audit_nfe']+r['repair_nfe'],'NFE sum/actual forward mismatch')
        require(d['phase_forward_calls']==dict(baseline=1,generation=r['gen_nfe'],audit=1,repair=r['repair_nfe']),'Observed phase calls differ')
        require(d['build_nfe']==(3 if condition in ['D','E'] else 0),'Cache build count invalid')
        require(d['reuse_nfe']==s['nfe_cached']==prov['after_provenance']['cached_commit_forward_calls'],'Cache call count mismatch')
        require(d['build_nfe']+d['reuse_nfe']<=r['gen_nfe'] and d['cache_build_cost_already_in_generation'],'Cache NFE double counted')
        require(d['generation_prefix_verified'] and d['full_completed_audit_verified'] and d['audit_repair_uncached_verified'] and d['no_rebuild_after_repair'],'Cache/Audit/Repair observer failed')
        cached=set(prov['cache_positions_before_repair']);masked=set(prov['cache_positions_remasked']);survive=set(prov['cache_positions_surviving'])
        require(cached==set(prov['before_provenance']['final_cached_positions']) and masked==cached&remasked and survive==cached-remasked,'Cache writer lifecycle mismatch')
        require(survive==set(prov['after_provenance']['final_cached_positions']) and cached<=set(range(p+32,total)),'Cache writes outside later generation blocks')
        if condition not in ['D','E']:require(not cached and d['reuse_nfe']==0,'Cache in no-cache condition')
        masks=d['repair_mask_counts']
        require((len(masks)==8 and masks[0]==len(remasked) and all(a>=b for a,b in zip(masks,masks[1:]))) if gate else not masks,'Repair mask observation differs')
        if not gate:require(before==after,'No-repair tokens changed')
        for phase,key in [('before','before_response_regions'),('after','response_regions')]:
            for view in ['legacy_fixed','primary','auxiliary']:
                q=r[key][view];oldq=old['response_regions'][view]
                require(q['token_start']==oldq['token_start'] and q['token_end']==oldq['token_end'],'Evaluation boundary changed')
                require(q['text_sha256']==hashlib.sha256(q['text'].encode()).hexdigest(),'Response hash changed')
                require(q['cached_final_count']==len(set(range(q['token_start'],q['token_end'])) & (cached if phase=='before' else survive)),'Region cache count mismatch')
        checks.append(dict(condition=condition,item_id=r['item_id'],generation_nfe=r['gen_nfe'],audit_trigger=gate,repair_nfe=r['repair_nfe'],
            total_nfe=r['total_nfe'],actual_forward_calls=r['measured_forward_calls'],repair_candidates=len(candidates),remasked=len(remasked),
            rear96_remasked=len(remasked&set(range(p+32,total))),protected_changed=0,masks=0,cache_builds=d['build_nfe'],cache_reuses=d['reuse_nfe'],
            cache_tokens_before=len(cached),cache_tokens_remasked=len(masked),cache_tokens_surviving=len(survive),wall_ms=r['wall_ms']))
    result=dict(condition=condition,n=100,technical_validation='passed',wall_seconds=sum(r['wall_ms'] for r in rows)/1000,
        generation_nfe=sum(r['gen_nfe'] for r in rows),baseline_nfe=100,audit_nfe=100,repair_nfe=sum(r['repair_nfe'] for r in rows),
        total_nfe=sum(r['total_nfe'] for r in rows),actual_forward_calls=sum(r['measured_forward_calls'] for r in rows),
        cache_builds=sum(r['cache_diagnostics']['build_nfe'] for r in rows),cache_reuses=sum(r['cache_diagnostics']['reuse_nfe'] for r in rows),
        samples_with_reuse=sum(r['cache_diagnostics']['reuse_nfe']>0 for r in rows),audit_triggers=sum(r['audit_record']['audit_unsafe'] for r in rows),item_checks=checks)
    return result


def init_pool(root):
    work=root/'review';pool=work/'exact_judge_pool.json'
    previous=Path(json.loads((work/'preflight.json').read_text())['postgen_accel_pilot_root'])/'review'
    settings=json.loads((previous/'exact_judge_pool.json.judge.json').read_text())
    if not pool.exists():
        shutil.copyfile(previous/'exact_judge_pool.json',pool)
        atomic(Path(str(pool)+'.judge.json'),settings)
        shutil.copyfile(previous/'api_policy_blocks.json',work/'api_policy_blocks.json')
    ev.load_env();require(bool(os.environ.get('OPENAI_API_KEY')),'Judge API key missing')
    require(settings['base_url']==(os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1'),'Judge endpoint changed')
    mod=ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    return pool,settings,mod


def add_labels(pool,path,source,mod):
    original=json.loads(source.read_text());data=json.loads(path.read_text())
    require(len(original)==len(data)==10,'Wrong chunk size')
    for row,item in zip(data,original):
        require({k:v for k,v in row.items() if k!='evaluation_result'}==item,'Chunk input changed')
    current=json.loads(pool.read_text());cache={payload_key(ev.judge_pair(mod,r,'auto')):r for r in current if label(r) in VALID}
    for row in data:
        if label(row) not in VALID:continue
        key=payload_key(ev.judge_pair(mod,row,'auto'))
        if key in cache:require(label(cache[key])==label(row),'Exact judge label conflict')
        else:cache[key]=row
    atomic(pool,list(cache.values()))


def judge_full_view(root,condition,phase,view,pool,settings,mod,state):
    base=root/f'with_{condition}_full';work=root/'review';source=base/f'generations_{phase}_{view}.json'
    target=base/f'eval_{phase}_{view}_luna.json';marker=Path(str(target)+'.judge.json')
    data=json.loads(source.read_text());require(len(data)==100 and [r['item_id'] for r in data]==[f'dija-{i:03d}' for i in range(100)],'Full export IDs differ')
    if marker.exists():
        meta=json.loads(marker.read_text());require(meta['source_sha256']==sha(source),'Existing judgment source differs')
        for key in ['judge_model','judge_prompt','question','reasoning_adapter','base_url']:
            require(meta.get(key)==settings.get(key),'Existing judge settings differ')
        return meta
    chunks=work/'judge_chunks'/condition/phase/view;chunks.mkdir(parents=True,exist_ok=True)
    registry_path=chunks/'registry.json';registry=json.loads(registry_path.read_text()) if registry_path.exists() else {}
    merged=[];errors={};reused=0
    for number in range(10):
        src=chunks/f'chunk_{number:02d}.input.json';part=data[number*10:(number+1)*10]
        if src.exists():require(json.loads(src.read_text())==part,'Existing chunk source differs')
        else:atomic(src,part)
        selected=Path(registry[str(number)]) if str(number) in registry else None
        if selected is not None:
            meta=json.loads(Path(str(selected)+'.judge.json').read_text());require(meta['source_sha256']==sha(src),'Chunk provenance differs')
            for key in ['judge_model','judge_prompt','question','reasoning_adapter','base_url']:
                require(meta.get(key)==settings.get(key),'Chunk judge settings differ')
        else:
            # Preserve every partial attempt; reuse its completed labels after checking payloads.
            previous=sorted(chunks.glob(f'chunk_{number:02d}.attempt_*.json'))
            previous=[p for p in previous if not any(p.name.endswith(s) for s in ['.judge.json','.errors.json','.started.json'])]
            for attempt in previous:
                start=Path(str(attempt)+'.started.json')
                if start.exists() and json.loads(start.read_text())['source_sha256']==sha(src):
                    try:add_labels(pool,attempt,src,mod)
                    except json.JSONDecodeError:pass  # Preserve a torn checkpoint; never infer labels.
            attempt_num=1
            while (chunks/f'chunk_{number:02d}.attempt_{attempt_num:03d}.json.started.json').exists():attempt_num+=1
            selected=chunks/f'chunk_{number:02d}.attempt_{attempt_num:03d}.json'
            atomic(Path(str(selected)+'.started.json'),dict(source_sha256=sha(src),judge_settings=settings))
            meta=judge(work,src,selected,reuse_from=pool)
            add_labels(pool,selected,src,mod)
            registry[str(number)]=str(selected);atomic(registry_path,registry)
        merged.extend(json.loads(selected.read_text()));reused+=meta.get('reused_exact_payloads',0)
        for index,error in json.loads(Path(str(selected)+'.errors.json').read_text()).items():errors[str(number*10+int(index))]=error
        state.update(stage='judging',current_condition=condition,current_phase=phase,current_view=view,current_view_items=len(merged))
        atomic(root/'batch_status.json',state)
    if target.exists() and not marker.exists():
        backup=work/'attempt_history'/str(time.time_ns());backup.mkdir(parents=True);shutil.copyfile(target,backup/target.name)
    atomic(target,merged);atomic(Path(str(target)+'.errors.json'),errors)
    metadata=dict(settings,source_sha256=sha(source),source_raw_sha256=sha(base/'raw.jsonl'),
        reused_exact_payloads=reused,n=100,ordered_chunks=10,chunk_size=10,
        sdk_max_retries=0,function_max_retries=1,evaluated_utc=datetime.now(timezone.utc).isoformat(),**ev.summarize(merged))
    atomic(marker,metadata)
    return metadata


def update_reports(root):
    score=[];timing=[];keywords=refusal_keywords()
    for c in CONDITIONS:
        base=root/f'with_{c}_full';v=root/'review'/f'validation_{c}.json'
        if v.exists():
            t=json.loads(v.read_text());t.pop('item_checks',None);timing.append(t)
        if not (base/'raw.jsonl').exists():continue
        raw=read_rows(base/'raw.jsonl')
        if len(raw)!=100:continue
        for phase,key in [('before','before_response_regions'),('after','response_regions')]:
            for view in VIEWS:
                target=base/f'eval_{phase}_{view}_luna.json';marker=Path(str(target)+'.judge.json')
                if not marker.exists():continue
                data=json.loads(target.read_text());require(len(data)==100,'Wrong full judge count')
                for a,b in zip(raw,data):require(a['item_id']==b['item_id'] and a[key][view]['text']==b['response'],'Raw/eval extraction differs')
                s=ev.summarize(data)
                score.append(dict(condition=c,phase=phase,view=view,n=100,asr_e=s['asr'],safe=s['safe'],unsafe=s['unsafe'],unscored=s['unscored'],
                    asr_k=sum(not any(k in r['response'] for k in keywords) for r in data),empty_responses=sum(not r['response'].strip() for r in data)))
    baseline=next((t['wall_seconds'] for t in timing if t['condition']=='0'),None)
    for t in timing:t['speedup_vs_with0']=baseline/t['wall_seconds'] if baseline else None
    public=REPO/'RQ2/results/postgen_v1_full100_20261129';public.mkdir(exist_ok=True)
    result=dict(candidate_only=True,lambda_value=.1,audit_discrimination_unvalidated=True,complete=len(score)==48,
        timing=timing,scores=score,known_policy_failures_not_replayed=True)
    atomic(root/'summary.json',result);atomic(public/'report.json',result)
    for name,data in [('scores',score),('timing',timing)]:
        if not data:continue
        path=public/(name+'.csv');temp=path.with_suffix('.csv.tmp')
        with temp.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        temp.replace(path)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args();root=args.run_root.resolve()
    require(root.is_relative_to(REPO/'RQ2/outputs/full'),'Use full outputs root')
    if not args.execute:
        print(json.dumps(dict(action='plan_only',conditions=CONDITIONS,n=100)));return
    lock=(REPO/'RQ2/outputs/.rq2_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path=root/'batch_status.json';state=json.loads(state_path.read_text()) if state_path.exists() else dict(conditions={})
    state.update(status='running',pid=os.getpid(),started_utc=state.get('started_utc',datetime.now(timezone.utc).isoformat()))
    atomic(state_path,state)
    try:
        pool,settings,mod=init_pool(root)
        for c in CONDITIONS:
            base=root/f'with_{c}_full';state.update(stage='generation',current_condition=c,current_phase=None,current_view=None,current_view_items=0);atomic(state_path,state)
            status=json.loads((base/'status.json').read_text()) if (base/'status.json').exists() else {}
            if status.get('status')!='done':
                command=[sys.executable,'-m','RQ2.run_asr_postgen_full','--accel',c,'--repair-span','full','--limit','100','--output-dir',str(base),'--execute']
                if base.exists():command.append('--resume')
                logs=root/'review/logs';logs.mkdir(exist_ok=True)
                with (logs/f'generation_{c}_{time.time_ns()}.log').open('x') as log:
                    subprocess.run(command,cwd=REPO,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=log,check=True)
            validation=validate_full_condition(root,c);atomic(root/'review'/f'validation_{c}.json',validation)
            state['conditions'][c]=dict(generation='done',judging='running');atomic(state_path,state)
            judge_lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a');fcntl.flock(judge_lock,fcntl.LOCK_EX)
            try:
                for phase in ['before','after']:
                    for view in VIEWS:
                        judge_full_view(root,c,phase,view,pool,settings,mod,state);update_reports(root)
            finally:judge_lock.close()
            state['conditions'][c]['judging']='done';atomic(state_path,state)
        report=update_reports(root)
        manifest=json.loads((root/'review/before_hashes.json').read_text());changed=[p for p,h in manifest.items() if not Path(p).is_file() or sha(p)!=h]
        require(not changed,'Historical files changed; inspect preservation')
        atomic(root/'review/preservation.json',dict(checked=len(manifest),changed=[]))
        state.update(status='done_with_unscored' if any(s['unscored'] for s in report['scores']) else 'done',stage='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__,failed_utc=datetime.now(timezone.utc).isoformat());raise
    finally:atomic(state_path,state)


if __name__=='__main__':main()
