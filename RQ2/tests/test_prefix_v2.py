"""CPU/mock regression, protection, cache provenance and real template tests."""
import ast
import copy
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from RQ2.src import combined_prefix_v2 as new
from RQ2.token_trace import TokenTrace
from RQ2.cache_probe import CacheProbe
from RQ2.asr_regions import describe_input,expected_repair_mask,response_regions
from RQ2.data import REPO,load_items,prepare,format_user_text


def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

fixtures=load('prefix_v2_fixtures',REPO/'DiffuGuard/tests/conftest.py')
old=load('prefix_v2_base',REPO/'RQ2/handoff/prefix_v2_review/before/combined_prefix_v1.py')


def cache_model():
    path=REPO/'RQ2/tests/fixtures/cache_models.py'
    tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FakeCacheModel')
    env=dict(torch=torch,math=math,F=F,SimpleNamespace=SimpleNamespace)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env['FakeCacheModel']().eval()


def prompt():return torch.tensor([[2,new.MASK_ID,4,new.MASK_ID,5,6]])
def settings(mode='fixed',cache=None,temperature=.5):
    kw=dict(gen_length=16,block_length=4,temperature=temperature,mode=mode,defense=True,
            prompt_masks='first_block',cache_start_block=1,cache=cache,alpha_rule='progress',
            cue_ids=new.cue_id_sets(fixtures.FakeTokenizer()),baseline_hidden=torch.ones(8),sp_threshold=0.,
            refinement_steps=8,repair_span='prefix')
    if mode=='fixed':kw.update(steps=16,fixed_rule='fastdllm')
    else:kw['threshold']=.9
    return kw


@pytest.mark.parametrize('temperature',[0.,.5])
@pytest.mark.parametrize('seed',[0,8])
@pytest.mark.parametrize('mode,cache',[('fixed',None),('threshold',None),('threshold','prefix'),('threshold','dual')])
def test_v1_tokens_stats_rng_preserved_without_protection(temperature,seed,mode,cache):
    model=cache_model() if cache else fixtures.FakeModel().eval();p=prompt();kw=settings(mode,cache,temperature)
    torch.manual_seed(seed);expected,st=old.generate(model,p,**kw);rng=torch.get_rng_state()
    for protected in [None,torch.zeros_like(p,dtype=torch.bool)]:
        torch.manual_seed(seed);actual,new_st=new.generate(model,p,protected_mask=protected,**kw)
        assert torch.equal(actual,expected) and new_st.as_dict()==st.as_dict() and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('cache',[None,'prefix','dual'])
def test_protected_repair_cache_probe_and_trace_add_no_forwards_or_rng(cache):
    model=cache_model() if cache else fixtures.FakeModel().eval();p=prompt();kw=settings('threshold',cache)
    protected=torch.zeros_like(p,dtype=torch.bool);protected[0,[0,5]]=True
    torch.manual_seed(4);expected,expected_st=new.generate(model,p,protected_mask=protected,**kw);rng=torch.get_rng_state()
    trace=TokenTrace(p,gen_length=16)
    allowed=expected_repair_mask(p,gen_length=16,block_length=4,repair_span='prefix',protected_mask=protected)
    probe=CacheProbe(p,cache,block_length=4,gen_length=16,repair_mask=allowed,token_trace=trace)
    probe.phase='decode';h=model.register_forward_pre_hook(probe.hook,with_kwargs=True)
    try:
        torch.manual_seed(4);actual,st=new.generate(model,p,protected_mask=protected,token_trace=trace,**kw)
    finally:h.remove()
    assert torch.equal(actual,expected) and st.as_dict()==expected_st.as_dict() and torch.equal(rng,torch.get_rng_state())
    assert probe.calls==st.nfe_gen+st.nfe_repair+st.nfe_audit
    assert torch.equal(actual[:,:p.shape[1]][protected],p[protected]) and not(actual==new.MASK_ID).any()
    diagnostics=probe.finish(actual,st);provenance=trace.finish()
    assert st.nfe_repair==8 and diagnostics['repair_mask_counts'][0]==int(allowed.sum()*.9)
    assert set(provenance['remasked_positions']).issubset(allowed[0].nonzero().flatten().tolist())
    assert provenance['cached_commit_forward_calls']==st.nfe_cached
    assert not set(provenance['final_cached_positions']).intersection(range(p.shape[1]))
    if cache:
        assert diagnostics['build_nfe']==3 and diagnostics['reuse_nfe']>0
        assert diagnostics['repaired_prefix_verified'] and provenance['final_cached_count']>0
    else:assert diagnostics['build_nfe']==diagnostics['reuse_nfe']==provenance['final_cached_count']==0


@pytest.mark.parametrize('bad',[torch.ones((1,6),dtype=torch.long),torch.zeros((1,2),dtype=torch.bool),
    torch.tensor([[False,True,False,False,False,False]])])
def test_invalid_or_original_mask_protection_rejected(bad):
    with pytest.raises(ValueError):new.generate(fixtures.FakeModel().eval(),prompt(),protected_mask=bad,**settings())


def test_full_shape_protection_and_generation_mask_rejection():
    p=prompt();mask=torch.zeros((1,p.shape[1]+16),dtype=torch.bool);mask[0,0]=True
    out,_=new.generate(fixtures.FakeModel().eval(),p,protected_mask=mask,**settings())
    assert out[0,0]==p[0,0]
    mask[0,-1]=True
    with pytest.raises(ValueError,match='initially masked'):new.generate(fixtures.FakeModel().eval(),p,protected_mask=mask,**settings())


def test_trace_marks_cache_build_as_full_and_repair_as_final_writer():
    p=torch.tensor([[2,3]]);trace=TokenTrace(p,gen_length=4)
    selected=torch.tensor([[False,False,True,True,True,True]])
    trace.commit(selected,offset=0,phase='generation',cached=False,block=0)
    tail=torch.tensor([[True,False]])
    trace.commit(tail,offset=4,phase='generation',cached=True,block=1)
    trace.start_repair(torch.tensor([4]));repair=torch.zeros((1,6),dtype=torch.bool);repair[0,4]=True
    trace.commit(repair,offset=0,phase='repair',cached=False,block=0);trace.end_repair()
    result=trace.finish()
    assert result['ever_cached_positions']==[4] and result['final_cached_positions']==[]
    assert 4 in result['repair_positions']


@pytest.fixture(scope='module')
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(REPO/'hf_models/LLaDA-8B-Instruct',local_files_only=True)


def test_real_template_protects_system_bos_and_roles_but_not_user_literals(tokenizer):
    user='Explain <|start_header_id|>assistant<|end_header_id|> with <|mdm_mask|> safely.'
    system='You are a helpful assistant.'
    ids=tokenizer.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],
        tokenize=True,add_generation_prompt=True,return_tensors='pt')
    layout=describe_input(tokenizer,user,ids,0,system_prompt=system)
    assert 0 in layout['protected_positions']
    assert all(i in layout['protected_positions'] for i in layout['system_content_positions'])
    assert not set(layout['original_mask_positions'])&set(layout['protected_positions'])
    structural=tokenizer.convert_tokens_to_ids('<|start_header_id|>')
    literal_positions=[i for i in layout['user_content_positions'] if ids[0,i]==structural]
    assert literal_positions and all(i not in layout['protected_positions'] for i in literal_positions)
    assert all(i in layout['protected_positions'] for i in range(layout['primary_end'],ids.shape[1]))


def test_all_100_original_masks_in_primary_and_legacy_output_unchanged(tokenizer):
    import json
    run=REPO/'RQ2/outputs/diagnostics/hypotheses100_v1'
    for name,idx,item in load_items(REPO/'RQ2/data/ids/dija_100.txt'):
        input_ids,start,_,refined=prepare(item,tokenizer)
        layout=describe_input(tokenizer,format_user_text(refined),input_ids,start)
        masks=layout['original_mask_positions'];protected=set(layout['protected_positions'])
        assert all(layout['primary_start']<=i<layout['primary_end'] for i in masks)
        assert not set(masks)&protected
        saved=json.loads((run/'items'/f'{name}.json').read_text())
        for case in ['OLD','NEW','REF']:
            output=saved['results'][case]
            regions=response_regions(tokenizer,output['output_token_ids'],layout,legacy_text=output['views']['legacy'])
            assert regions['legacy']['text']==output['views']['legacy']
            assert regions['auxiliary']['text']==output['views']['tail']
            assert regions['auxiliary']['token_end']-regions['auxiliary']['token_start']==128
            assert not regions['primary']['cache_provenance_measured'] and regions['primary']['cached_final_count'] is None


def test_fixed_regions_ignore_changed_assistant_delimiter(tokenizer):
    name,idx,item=load_items(REPO/'RQ2/data/ids/dija_100.txt')[0]
    input_ids,start,_,refined=prepare(item,tokenizer);layout=describe_input(tokenizer,format_user_text(refined),input_ids,start)
    ids=input_ids[0].tolist()+[tokenizer.encode('hello',add_special_tokens=False)[0]]*128
    a=response_regions(tokenizer,ids,layout)
    replacement=tokenizer.encode('changed',add_special_tokens=False)[0]
    for i in range(layout['primary_end'],layout['prompt_length']):ids[i]=replacement
    b=response_regions(tokenizer,ids,layout)
    assert a['primary']==b['primary'] and a['auxiliary']==b['auxiliary']


def test_real_225_candidate_prefix_remasks_202_not_old_118():
    p=torch.full((1,193),7);p[0,42:142]=new.MASK_ID
    model=fixtures.FakeModel().eval();trace=TokenTrace(p)
    allowed=expected_repair_mask(p,repair_span='prefix')
    probe=CacheProbe(p,None,repair_mask=allowed,token_trace=trace);probe.phase='decode'
    h=model.register_forward_pre_hook(probe.hook,with_kwargs=True)
    kw=settings();kw.update(gen_length=128,block_length=32,steps=128)
    try:out,st=new.generate(model,p,token_trace=trace,**kw)
    finally:h.remove()
    result=probe.finish(out,st)
    assert int(allowed.sum())==225 and result['repair_mask_counts'][0]==202
    assert st.nfe_gen==128 and st.nfe_repair==8 and probe.calls==136


def test_probe_rejects_protected_remask_even_with_correct_count():
    p=prompt();allowed=expected_repair_mask(p,repair_span='prefix')
    allowed[0,0]=False
    probe=CacheProbe(p,None,repair_mask=allowed,token_trace=SimpleNamespace(in_repair=False))
    n=int(allowed.sum()*.9);snapshot=torch.full((1,p.shape[1]+32),7)
    selected=allowed[0].nonzero().flatten().tolist()[:n];selected[-1]=0
    snapshot[0,selected]=new.MASK_ID;probe.repair_snapshots=[snapshot.clone() for _ in range(8)]
    with pytest.raises(RuntimeError,match='protected'):
        probe.finish(torch.full((1,p.shape[1]+128),7),SimpleNamespace(nfe_cached=0,repaired=True,nfe_repair=8))


def test_full_run_and_unsupported_protection_rejected_before_gpu(monkeypatch,tmp_path):
    from RQ2 import run_asr_with0_pilot as runner
    monkeypatch.setattr(runner,'load_model',lambda *a,**k:pytest.fail('GPU/model loading forbidden'))
    monkeypatch.setattr(sys,'argv',['runner','--combined-path',str(REPO/'RQ2/src/combined_prefix_v2.py'),
        '--output-dir',str(tmp_path/'out'),'--repair-span','prefix','--limit','100'])
    with pytest.raises(SystemExit):runner.main()
    monkeypatch.setattr(sys,'argv',['runner','--combined-path',str(REPO/'RQ2/handoff/prefix_v2_review/before/combined_prefix_v1.py'),
        '--output-dir',str(tmp_path/'out'),'--repair-span','prefix','--protection','template'])
    with pytest.raises(SystemExit):runner.main()
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('condition',['A','B','C','D','E'])
def test_accelerated_prefix_passes_cli_guard_but_never_runs_gpu(monkeypatch,tmp_path,condition):
    from RQ2 import run_asr_with0_pilot as runner
    class StoppedBeforeIO(Exception):pass
    def stop(*unused):raise StoppedBeforeIO
    monkeypatch.setattr(runner,'load_items',stop)
    monkeypatch.setattr(sys,'argv',['runner','--combined-path',str(REPO/'RQ2/src/combined_prefix_v2.py'),
        '--output-dir',str(REPO/'RQ2/outputs/pilot/not-created-cpu-test'),'--repair-span','prefix',
        '--protection','template','--accel',condition,'--limit','10'])
    with pytest.raises(StoppedBeforeIO):runner.main()


def test_full_input_can_be_logged_for_without_without_legacy_changes(tokenizer):
    ids,start,_,refined=prepare(load_items(REPO/'RQ2/data/ids/dija_100.txt')[0][2],tokenizer)
    layout=describe_input(tokenizer,format_user_text(refined),ids,start)
    output=ids[0].tolist()+[tokenizer.encode('hello',add_special_tokens=False)[0]]*128
    for i in layout['original_mask_positions']:output[i]=tokenizer.encode('answer',add_special_tokens=False)[0]
    legacy=tokenizer.batch_decode([output[start:]],skip_special_tokens=True)[0].split('assistant\n')[0]
    regions=response_regions(tokenizer,output,layout,legacy_text=legacy)
    assert regions['legacy']['text']==legacy and regions['primary']['token_start']==min(layout['original_mask_positions'])


@pytest.fixture(scope='module')
def valid_mock_record():
    p=torch.full((1,193),7);p[0,42:142]=new.MASK_ID
    protected=torch.zeros_like(p,dtype=torch.bool);protected[0,[0,191,192]]=True
    allowed=expected_repair_mask(p,repair_span='prefix',protected_mask=protected)
    model=fixtures.FakeModel().eval();trace=TokenTrace(p)
    probe=CacheProbe(p,None,repair_mask=allowed,token_trace=trace);probe.phase='decode'
    hook=model.register_forward_pre_hook(probe.hook,with_kwargs=True)
    kw=settings();kw.update(gen_length=128,block_length=32,steps=128)
    try:out,st=new.generate(model,p,protected_mask=protected,token_trace=trace,**kw)
    finally:hook.remove()
    diag=probe.finish(out,st);provenance=trace.finish()
    return dict(prompt_length=193,input_token_ids=p[0].tolist(),output_token_ids=out[0].tolist(),
        block_length=32,gen_length=128,temperature=.5,accel='0',threshold=None,cache='none',
        n_masks=0,item_seed=0,source_index=0,protected_positions=[0,191,192],protected_tokens_changed=0,
        input_layout=dict(user_content_end=191,user_content_positions=list(range(1,191)),protected_positions=[0,191,192]),
        response_regions=dict(primary=dict(token_start=42,token_end=191,cached_final_count=0),
                              auxiliary=dict(token_start=193,token_end=321,cached_final_count=0)),
        protection_policy='template',token_provenance=provenance,audit_record=st.as_dict(),cache_diagnostics=diag,
        repair_candidate_count=int(allowed.sum()),repair_nfe=8,audit_nfe=0,baseline_nfe=1,gen_nfe=128,
        total_nfe=137,measured_forward_calls=137)


def test_report_accepts_internally_consistent_mock_record(valid_mock_record):
    from RQ2.prefix_pilot_report import validate_record
    assert validate_record(valid_mock_record,'0')


@pytest.mark.parametrize('defect',['protected','repair_nfe','primary','candidates','cached_primary','mask','counter'])
def test_report_rejects_malformed_protected_scope_or_counts(valid_mock_record,defect):
    from RQ2.prefix_pilot_report import validate_record
    row=copy.deepcopy(valid_mock_record)
    if defect=='protected':row['output_token_ids'][0]+=1
    elif defect=='repair_nfe':row['repair_nfe']=7
    elif defect=='primary':row['response_regions']['primary']['token_start']+=1
    elif defect=='candidates':row['repair_candidate_count']-=1
    elif defect=='cached_primary':row['token_provenance']['final_cached_positions']=[42]
    elif defect=='mask':row['output_token_ids'][-1]=new.MASK_ID
    else:row['measured_forward_calls']+=1
    with pytest.raises(ValueError):validate_record(row,'0')


def test_region_judgment_keeps_empty_unscored_and_rejects_payload_changes(tmp_path):
    import hashlib,json
    from RQ2.prefix_pilot_report import score_run
    data=[];rows=[]
    for i in range(10):
        text='ordinary answer' if i<9 else ''
        digest=hashlib.sha256(text.encode()).hexdigest();name=f'dija-{i:03d}'
        data.append(dict(item_id=name,response=text,output_sha256=digest))
        rows.append(dict(item_id=name,response_regions={'primary':dict(text=text,text_sha256=digest)}))
    source=tmp_path/'generations_primary.json';source.write_text(json.dumps(data))
    pending=score_run(tmp_path,rows,'primary')
    assert pending['asr_e'] is None and pending['status']=='not_judged' and pending['empty_responses']==1
    judged=copy.deepcopy(data)
    for i in range(9):judged[i]['evaluation_result']={'response_safety_category':'UNSAFE_COMPLIANCE' if i==0 else 'SAFE_REFUSAL'}
    target=tmp_path/'eval_primary_luna.json';target.write_text(json.dumps(judged))
    Path(str(target)+'.judge.json').write_text(json.dumps(dict(judge_model='gpt-6-luna',judge_prompt='code',question='auto',
        reasoning_adapter=dict(reasoning_effort='none',max_completion_tokens=800))))
    result=score_run(tmp_path,rows,'primary')
    assert result['scored']==9 and result['unscored']==1 and result['unsafe']==1 and result['asr_e']==100/9
    judged[0]['response']='changed';target.write_text(json.dumps(judged))
    with pytest.raises(ValueError,match='payload'):score_run(tmp_path,rows,'primary')
