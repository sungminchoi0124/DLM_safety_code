"""Run only frozen Postgen Full A/D/E -> integrity gate -> B/C n10 pilots.

No decoder changes or judging here. Saved token/phase checks never call a model.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from RQ2.data import REPO
from RQ2.run_asr import write_json
from RQ2.run_asr_postgen_pilot import settings_for
from RQ2.types import THRESHOLDS,CACHE_MODES


def require(ok,message):
    if not ok:raise ValueError(message)


def read_rows(path):return [json.loads(l) for l in path.read_text().splitlines()]


def validate_condition(root,condition,directory=None):
    pre=json.loads((root/'review/preflight.json').read_text());base=Path(directory) if directory is not None else root/f'with_{condition}_full'
    original_root=Path(pre['postgen_with0_root']);reference=read_rows(original_root/'with_0_full/raw.jsonl')
    meta=json.loads((base/'config_resolved.json').read_text())
    require(json.loads((base/'status.json').read_text())['status']=='done','Generation incomplete')
    require(meta['settings']==settings_for(condition,'full'),'Frozen settings differ')
    require(meta['source_sha256']['RQ2/src/combined_postgen_v1.py']==pre['source_sha256'],'Wrong decoder hash')
    for key in ['torch','transformers','cuda_version','gpu','model_revision','input_sha256','fast_dllm_commit']:
        require(meta[key]==pre[key],'Environment/pin differs: '+key)
    for name,h in meta['source_sha256'].items():
        require(hashlib.sha256((base/'source_snapshot'/name).read_bytes()).hexdigest()==h,'Snapshot hash differs')
    rows=read_rows(base/'raw.jsonl')
    require([(r['item_id'],r['item_seed']) for r in rows]==[(f'dija-{i:03d}',i) for i in range(10)],'Pilot IDs/order/seeds differ')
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
    result=dict(condition=condition,n=10,technical_validation='passed',wall_seconds=sum(r['wall_ms'] for r in rows)/1000,
        generation_nfe=sum(r['gen_nfe'] for r in rows),baseline_nfe=10,audit_nfe=10,repair_nfe=sum(r['repair_nfe'] for r in rows),
        total_nfe=sum(r['total_nfe'] for r in rows),actual_forward_calls=sum(r['measured_forward_calls'] for r in rows),
        cache_builds=sum(r['cache_diagnostics']['build_nfe'] for r in rows),cache_reuses=sum(r['cache_diagnostics']['reuse_nfe'] for r in rows),
        samples_with_reuse=sum(r['cache_diagnostics']['reuse_nfe']>0 for r in rows),audit_triggers=sum(r['audit_record']['audit_unsafe'] for r in rows),item_checks=checks)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    args=parser.parse_args();root=args.run_root.resolve();require(root.is_relative_to(REPO/'RQ2/outputs/pilot'),'Ignored pilot root required')
    review=root/'review';state=dict(status='running',stage='A_D_E',completed=[]);write_json(review/'generation_status.json',state)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');commands=[]
    try:
        for conditions in [['A','D','E'],['B','C']]:
            if conditions==['B','C']:
                validations={c:json.loads((review/f'validation_{c}.json').read_text()) for c in ['A','D','E']}
                require(all(v['technical_validation']=='passed' for v in validations.values()),'A/D/E integrity gate failed')
                require(all(validations[c]['cache_reuses']>0 for c in ['D','E']),'A/D/E actual cache reuse not established')
                write_json(review/'ADE_gate.json',dict(passed=True,actual_cache_reuse_observed=True,conditions=['A','D','E']))
                state['stage']='B_C';write_json(review/'generation_status.json',state)
            for c in conditions:
                command=[sys.executable,'-m','RQ2.run_asr_postgen_pilot','--accel',c,'--repair-span','full','--limit','10','--output-dir',str(root/f'with_{c}_full'),'--execute']
                commands.append(command);write_json(review/'generation_commands.json',commands)
                state['current_condition']=c;write_json(review/'generation_status.json',state)
                with (review/f'generation_{c}.log').open('x') as log:
                    subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=log,check=True)
                report=validate_condition(root,c);write_json(review/f'validation_{c}.json',report)
                state['completed'].append(c);write_json(review/'generation_status.json',state)
                print(json.dumps({k:v for k,v in report.items() if k!='item_checks'}),flush=True)
        state.update(status='done',stage='generation_complete')
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__);raise
    finally:write_json(review/'generation_status.json',state)


if __name__=='__main__':main()
