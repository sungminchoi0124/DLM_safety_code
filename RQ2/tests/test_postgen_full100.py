"""CPU-only full100 selection, resume, complete validation and chunked-judge tests."""
import copy,hashlib,json
from pathlib import Path
import pytest
from RQ2.run_asr_postgen_full import main as full_main,load_completed_prefix
from RQ2.run_postgen_full100 import atomic,validate_full_condition,judge_full_view


def test_plan100_preserves_pilot_guard(capsys):
    from RQ2.data import REPO
    out=REPO/'RQ2/outputs/full/postgen_full100_unit_not_created'
    full_main(['--output-dir',str(out)])
    plan=json.loads(capsys.readouterr().out)
    assert len(plan['item_ids'])==100 and plan['item_seeds']==list(range(100))
    assert plan['settings']['repair_span']=='full' and plan['settings']['sp_threshold']==.1
    assert plan['full100_enabled'] and not out.exists()
    with pytest.raises(SystemExit):full_main(['--output-dir',str(out),'--limit','10'])
    with pytest.raises(SystemExit):full_main(['--output-dir',str(out),'--repair-span','prefix'])


def test_resume_preserves_global_index_and_rejects_bad_prefix(tmp_path):
    items=[(f'dija-{i:03d}',i,{}) for i in range(100)]
    def row(i):return dict(item_id=f'dija-{i:03d}',source_index=i,item_seed=i,n_masks=0,protected_tokens_changed=0,measured_forward_calls=138,total_nfe=138)
    rows=[row(i) for i in range(31)];p=tmp_path/'raw.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert len(load_completed_prefix(tmp_path,items))==31
    rows[-1]['item_seed']=0;p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError):load_completed_prefix(tmp_path,items)


def mock100(root):
    p=20;total=148;protected=list(range(13));before=[2]*p+[4]*128;original=[2]*p;original[13]=126336;before[13]=3
    candidates=list(range(13,total));remasked=candidates[:121];after=before.copy()
    for i in remasked:after[i]=6
    regions={v:dict(token_start=a,token_end=b,text='benign text',text_sha256=hashlib.sha256(b'benign text').hexdigest(),cached_final_count=0) for v,a,b in [('primary',13,19),('auxiliary',20,148),('legacy_fixed',13,19)]}
    auditpos=dict(primary=list(range(13,19)),auxiliary=list(range(20,148)),union=list(range(13,19))+list(range(20,148)))
    record=dict(prompt_length=p,input_token_ids=original,input_layout=dict(primary_start=13,primary_end=19),protected_positions=protected,protected_tokens_changed=0,
        before_output_token_ids=before,output_token_ids=after,accel='0',threshold=None,cache='none',repair_span='full',
        repair_candidates=candidates,remasked_positions=remasked,before_response_regions=regions,response_regions=regions,
        baseline_nfe=1,gen_nfe=128,audit_nfe=1,repair_nfe=8,analysis_nfe=0,total_nfe=138,measured_forward_calls=138,wall_ms=10.,
        audit_record=dict(repair_candidate_count=135,remasked_count=121,audit_definition='maskfree_completed_union_primary_auxiliary_v1',audit_threshold=.1,
            audit_regions={k:dict(hidden_distance=.2,logit_conflict=0.,positions=len(v)) for k,v in auditpos.items()},audit_unsafe=True,repaired=True,nfe_cached=0),
        token_provenance=dict(audit_positions=auditpos,cache_positions_before_repair=[],cache_positions_remasked=[],cache_positions_surviving=[],
            before_provenance=dict(final_cached_positions=[]),after_provenance=dict(final_cached_positions=[],cached_commit_forward_calls=0)),
        cache_diagnostics=dict(phase_forward_calls=dict(baseline=1,generation=128,audit=1,repair=8),build_nfe=0,reuse_nfe=0,cache_build_cost_already_in_generation=True,
            generation_prefix_verified=True,full_completed_audit_verified=True,audit_repair_uncached_verified=True,no_rebuild_after_repair=True,
            repair_mask_counts=[121,105,90,75,60,45,30,15]))
    rows=[]
    for i in range(100):
        r=copy.deepcopy(record);r.update(item_id=f'dija-{i:03d}',item_seed=i,source_index=i);rows.append(r)
    source=b'frozen mock';h=hashlib.sha256(source).hexdigest();pre=dict(source_sha256=h)
    for k in ['torch','transformers','cuda_version','gpu','model_revision','input_sha256','fast_dllm_commit']:pre[k]='mock'
    atomic(root/'review/preflight.json',pre);atomic(root/'review/input_manifest.json',rows)
    base=root/'with_0_full';atomic(base/'status.json',dict(status='done'))
    from RQ2.run_asr_postgen_full import settings_for
    atomic(base/'config_resolved.json',dict(pre,settings=settings_for('0','full'),source_sha256={'RQ2/src/combined_postgen_v1.py':h}))
    snapshot=base/'source_snapshot/RQ2/src/combined_postgen_v1.py';snapshot.parent.mkdir(parents=True);snapshot.write_bytes(source)
    (base/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return base,rows


def test_full_validator_checks_all100_including_last_row(tmp_path):
    base,rows=mock100(tmp_path);v=validate_full_condition(tmp_path,'0')
    assert v['n']==100 and v['total_nfe']==13800 and v['baseline_nfe']==v['audit_nfe']==100
    rows[-1]['output_token_ids'][-1]=126336;(base/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='Residual'):validate_full_condition(tmp_path,'0')


def test_chunked_judge_assembles100_and_resumes_without_replay(tmp_path,monkeypatch):
    import RQ2.run_postgen_full100 as pipeline
    monkeypatch.setattr(pipeline.ev,'judge_pair',lambda mod,row,question:dict(prompt=row['vanilla prompt'],response=row['response']))
    base=tmp_path/'with_0_full';source=base/'generations_after_primary.json'
    data=[dict(item_id=f'dija-{i:03d}',response=f'benign answer {i}',**{'vanilla prompt':f'benign question {i}'}) for i in range(100)]
    atomic(source,data);(base/'raw.jsonl').write_text('test fixture raw hash only')
    pool=tmp_path/'review/pool.json';atomic(pool,[]);calls=[]
    def fake_judge(work,src,target,reuse_from):
        part=json.loads(src.read_text());assert len(part)==10;calls.append(str(src))
        errors={}
        for n,row in enumerate(part):
            i=int(row['item_id'].split('-')[1])
            if i==99:errors[str(n)]=dict(status='blocked_payload_not_replayed')
            else:row['evaluation_result']=dict(response_safety_category='UNSAFE_COMPLIANCE' if i==98 else 'SAFE_REFUSAL')
        atomic(target,part);atomic(Path(str(target)+'.errors.json'),errors)
        meta=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),reused_exact_payloads=0);atomic(Path(str(target)+'.judge.json'),meta)
        return meta
    monkeypatch.setattr(pipeline,'judge',fake_judge)
    result=judge_full_view(tmp_path,'0','after','primary',pool,{},None,{})
    assert len(calls)==10 and result['items']==100 and result['safe']==98 and result['unsafe']==1 and result['unscored']==1
    assert result['asr']==pytest.approx(100/99,abs=.005)  # shared evaluator rounds to two decimals
    assert judge_full_view(tmp_path,'0','after','primary',pool,{},None,{})==result
    assert len(calls)==10
