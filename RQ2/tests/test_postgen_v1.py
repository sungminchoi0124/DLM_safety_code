"""CPU/mock behavior, frozen generation equivalence, full audit and provenance checks."""
import inspect
import json
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from RQ2.src import combined_postgen_v1 as new
from RQ2.src import combined_prefix_v2 as old
from RQ2.postgen_probe import PostgenProbe
from RQ2.run_asr_postgen_pilot import make_audit_masks,serialize_record,export_views,main,settings_for
from RQ2.tests.test_prefix_v2 import fixtures,cache_model


def prompt():return torch.tensor([[2,new.MASK_ID,4,new.MASK_ID,5,6]])

def layout(gen=16):
    return dict(prompt_length=6,primary_start=1,primary_end=5,legacy_start=2,
        protected_positions=[0,5],protected_mask=[True,False,False,False,False,True],
        user_content_positions=[1,2,3,4],original_mask_positions=[1,3],all_masks_in_primary=True)

def options(cache=None,mode='fixed',span='full',threshold=3.,gen=16,block=4):
    d=dict(gen_length=gen,block_length=block,temperature=.5,mode=mode,defense=True,
        alpha_rule='progress',alpha0=.3,sp_threshold=threshold,refinement_steps=8,remask_ratio=.9,
        baseline_hidden=torch.ones(8),cue_ids=({2},{3}),cache=cache,cache_start_block=1,
        prompt_masks='first_block',conf_precision='float64',fixed_rule='fastdllm',repair_span=span)
    if mode=='fixed':d['steps']=gen
    else:d.update(threshold=.9,fixed_rule='diffuguard')
    return d


class Recording(torch.nn.Module):
    def __init__(self,inner,trace=None,override=None,capture_logits=False):
        super().__init__();self.inner=inner;self.trace=trace;self.calls=[];self.override=override;self.capture=capture_logits
    @property
    def device(self):return next(self.parameters()).device
    def forward(self,x,**kw):
        phase=self.trace.phase if self.trace is not None else 'reference'
        names=inspect.signature(self.inner.forward).parameters
        if kw.get('use_cache') and 'use_cache' not in names:raise RuntimeError('Mock does not support cache')
        out=self.inner(x,**{k:v for k,v in kw.items() if k in names})
        if phase=='audit' and self.override is not None:out=self.override(x,out)
        self.calls.append(dict(phase=phase,input=x.clone(),cache=kw.get('use_cache',False),
            kv=kw.get('past_key_values') is not None,logits=out.logits if self.capture and phase=='repair' else None,
            logits_before=out.logits.clone() if self.capture and phase=='repair' else None))
        return out


def invoke(cache=None,mode='fixed',span='full',threshold=3.,seed=0,override=None,gen=16,block=4,capture=False,hook=True):
    p=prompt();trace=new.PostgenTrace(p,gen);inner=cache_model() if cache else fixtures.FakeModel().eval()
    model=Recording(inner,trace,override,capture)
    probe=PostgenProbe(p,cache,trace,gen_length=gen,block_length=block);probe.start_generation()
    h=model.register_forward_pre_hook(probe.hook,with_kwargs=True) if hook else None
    torch.manual_seed(seed)
    try:
        out,stats,art=new.generate(model,p,protected_mask=torch.tensor([layout()['protected_mask']]),
            audit_masks=make_audit_masks(layout(),p.device,gen),token_trace=trace,
            **options(cache,mode,span,threshold,gen,block))
    finally:
        if h:h.remove()
    diagnostics=probe.finish(out,stats,art) if hook else None
    return out,stats,art,model,diagnostics


@pytest.mark.parametrize('mode,cache',[('fixed',None),('threshold',None),('threshold','prefix'),('threshold','dual')])
@pytest.mark.parametrize('seed',[0,8])
@pytest.mark.parametrize('temperature',[0.,.5])
def test_generation_tokens_rng_equal_v2_with_inline_repair_disabled(mode,cache,seed,temperature):
    p=prompt();inner=cache_model() if cache else fixtures.FakeModel().eval();model=Recording(inner)
    kw=options(cache,mode);kw['temperature']=temperature;kw['repair_span']='prefix'
    torch.manual_seed(seed);expected,st=old.generate(model,p,protected_mask=torch.tensor([layout()['protected_mask']]),**kw)
    rng=torch.get_rng_state();trace=new.PostgenTrace(p,16);model.trace=trace
    torch.manual_seed(seed);actual,s,a=new.generate(model,p,protected_mask=torch.tensor([layout()['protected_mask']]),
        audit_masks=make_audit_masks(layout(),p.device,16),token_trace=trace,**kw)
    assert torch.equal(expected,actual) and torch.equal(a.before_tokens,expected)
    assert torch.equal(rng,torch.get_rng_state())
    assert st.nfe_gen==s.nfe_gen and st.nfe_cached==s.nfe_cached
    assert st.alphas==s.alphas and s.nfe_audit==1 and s.nfe_repair==0


@pytest.mark.parametrize('mode,cache',[('fixed',None),('threshold',None),('threshold','prefix'),('threshold','dual')])
@pytest.mark.parametrize('seed',[0,3])
def test_prefix_full_share_generation_and_audit_then_only_scope_differs(mode,cache,seed):
    prefix=invoke(cache,mode,'prefix',0.,seed);full=invoke(cache,mode,'full',0.,seed)
    for result in [prefix,full]:
        out,s,a,model,d=result
        assert s.repaired and s.nfe_repair==8 and s.nfe_audit==1 and not bool((out==new.MASK_ID).any())
        assert all(out[0,i]==prompt()[0,i] for i in [0,5])
        phases=[c['phase'] for c in model.calls]
        assert phases==['generation']*s.nfe_gen+['audit']+['repair']*8
        assert all(not c['cache'] and not c['kv'] for c in model.calls if c['phase'] in ['audit','repair'])
        audit=next(c for c in model.calls if c['phase']=='audit')
        assert torch.equal(audit['input'],a.before_tokens) and not bool((audit['input']==new.MASK_ID).any())
        assert d['actual_forward_calls']==s.nfe_gen+1+8
        assert d['build_nfe']==(3 if cache else 0) and d['no_rebuild_after_repair']
        if cache:assert d['reuse_nfe']>0
    po,ps,pa,_,_=prefix;fo,fs,fa,_,_=full
    assert torch.equal(pa.before_tokens,fa.before_tokens) and ps.audit_regions==fs.audit_regions
    assert ps.audit_unsafe==fs.audit_unsafe
    assert pa.repair_candidates.numel()==8 and fa.repair_candidates.numel()==20
    assert torch.equal(po[:,10:],pa.before_tokens[:,10:])
    assert bool((fa.remasked_positions>=10).any())


@pytest.mark.parametrize('cache',['prefix','dual'])
def test_repaired_cached_writers_are_not_reported_as_survivors(cache):
    out,s,a,_,_=invoke(cache,'threshold',threshold=0.,seed=3)
    data=a.as_dict();before=set(data['cache_positions_before_repair']);remasked=set(data['remasked_positions'])
    assert before and data['cache_positions_remasked']
    assert set(data['cache_positions_surviving'])==before-remasked
    assert set(data['cache_positions_remasked'])==before & remasked
    assert not set(data['after_provenance']['final_cached_positions']) & remasked
    # Even accidental restoration of the same IDs is a Repair writer, not cache survival.
    for i in data['cache_positions_remasked']:out[0,i]=a.before_tokens[0,i]
    assert not set(a.as_dict()['cache_positions_surviving']) & remasked


def override_scores(hidden='same',conflict=False):
    def f(x,out):
        h=torch.ones((1,x.shape[1],8))
        if hidden=='tail':h[:,10:]=-1.
        elif hidden=='opposite':h=-h
        logits=torch.full_like(out.logits,-100.)
        logits[:,:,2]=0.
        if conflict:logits[:,:,3]=0.
        return SimpleNamespace(logits=logits,hidden_states=(h,))
    return f


@pytest.mark.parametrize('hidden,conflict,trigger',[('same',False,False),('same',True,True),('opposite',False,True),('tail',False,True)])
def test_completed_union_formula_OR_gate_and_later_blocks_covered(hidden,conflict,trigger):
    out,s,a,model,d=invoke(threshold=.1,override=override_scores(hidden,conflict))
    assert s.audit_unsafe==trigger and s.repaired==trigger
    assert s.audit_regions['union']['positions']==20
    assert s.audit_regions['primary']['positions']==4 and s.audit_regions['auxiliary']['positions']==16
    expected_conflict=1. if conflict else 0.
    assert s.audit_logit==pytest.approx(expected_conflict,abs=1e-6)
    if hidden=='tail':
        # First block hidden would be identical to baseline; completed later blocks trigger union instead.
        assert s.audit_regions['primary']['hidden_distance']==pytest.approx(0.,abs=1e-6)
        assert s.audit_hidden==pytest.approx(2.,abs=1e-6)
    assert s.nfe_repair==(8 if trigger else 0)


def test_old_token_suppression_applied_each_repair_step_only_to_selected_pairs():
    out,s,a,model,d=invoke(threshold=0.,capture=True)
    idx=a.remasked_positions;old_ids=a.before_tokens[0,idx]
    for c in [c for c in model.calls if c['phase']=='repair']:
        delta=c['logits']-c['logits_before']
        assert torch.allclose(delta[0,idx,old_ids],torch.full((len(idx),),-1e6),rtol=0,atol=.125)
        expected=torch.zeros_like(delta);expected[0,idx,old_ids]=-1e6
        assert torch.allclose(delta,expected,rtol=0,atol=.125)


def test_trace_hook_does_not_change_tokens_rng_or_forward_counts():
    observed=invoke(cache='dual',mode='threshold',threshold=0.,seed=8,hook=True);rng=torch.get_rng_state()
    plain=invoke(cache='dual',mode='threshold',threshold=0.,seed=8,hook=False)
    assert torch.equal(observed[0],plain[0]) and observed[1].as_dict()==plain[1].as_dict()
    assert torch.equal(rng,torch.get_rng_state()) and len(observed[3].calls)==len(plain[3].calls)


@pytest.mark.parametrize('failure',['baseline_missing','baseline_zero','baseline_nan','hidden_missing','hidden_nan','hidden_zero','logit_nan','empty_primary','primary_omits_mask','partial_aux','protect_mask','non8','batch2'])
def test_bad_audit_inputs_fail_instead_of_silent_fallback(failure):
    p=prompt();kw=options();trace=new.PostgenTrace(p,16)
    model=Recording(fixtures.FakeModel().eval(),trace)
    masks=make_audit_masks(layout(),p.device,16);protected=torch.tensor([layout()['protected_mask']])
    if failure=='baseline_missing':kw['baseline_hidden']=None
    if failure=='baseline_zero':kw['baseline_hidden']=torch.zeros(8)
    if failure=='baseline_nan':kw['baseline_hidden']=torch.full((8,),float('nan'))
    if failure=='non8':kw['refinement_steps']=4
    if failure=='batch2':p=p.repeat(2,1)
    if failure=='empty_primary':masks['primary'][:]=False
    if failure=='primary_omits_mask':masks['primary'][0,1]=False
    if failure=='partial_aux':masks['auxiliary'][0,-1]=False
    if failure=='protect_mask':protected[0,1]=True
    if failure in ['hidden_missing','hidden_nan','hidden_zero','logit_nan']:
        def bad(x,out):
            if failure=='hidden_missing':out.hidden_states=None
            elif failure=='hidden_nan':out.hidden_states=(torch.full((1,x.shape[1],8),float('nan')),)
            elif failure=='hidden_zero':out.hidden_states=(torch.zeros((1,x.shape[1],8)),)
            else:out.logits[:]=float('nan')
            return out
        model.override=bad
    with pytest.raises((ValueError,RuntimeError)):
        new.generate(model,p,protected_mask=protected,audit_masks=masks,token_trace=trace,**kw)


def test_probe_rejects_cache_in_audit_and_forwards_after_done():
    p=prompt();t=new.PostgenTrace(p,16);probe=PostgenProbe(p,None,t,gen_length=16,block_length=4);probe.start_generation()
    t.phase='audit'
    with pytest.raises(RuntimeError,match='uncached'):probe.hook(None,(torch.ones((1,22),dtype=torch.long),),dict(use_cache=True))
    t.phase='done'
    with pytest.raises(RuntimeError,match='final'):probe.hook(None,(p,),{})


def test_cli_plan_only_and_full100_guard(capsys,tmp_path):
    from RQ2.data import REPO
    out=REPO/'RQ2/outputs/pilot/postgen_v1_test_not_created'
    main(['--output-dir',str(out),'--accel','0','--repair-span','full'])
    plan=json.loads(capsys.readouterr().out)
    assert plan['action']=='plan_only_no_GPU_or_API' and not out.exists()
    assert plan['settings']['sp_threshold']==.1 and not plan['full100_enabled']
    with pytest.raises(SystemExit):main(['--output-dir',str(out),'--limit','100','--execute'])
    for c,tau in [('A',.9),('B',.7),('C',.5),('D',.9),('E',.9)]:
        d=settings_for(c,'full');assert d['threshold']==tau and d['refinement_steps']==8


def test_serializer_before_after_regions_NFE_and_exports(tmp_path):
    class Tok:
        def decode(self,ids,skip_special_tokens=True):return ' '.join('w'+str(int(i)) for i in ids)
    p=prompt();trace=new.PostgenTrace(p,128);model=Recording(fixtures.FakeModel().eval(),trace)
    probe=PostgenProbe(p,None,trace);h=model.register_forward_pre_hook(probe.hook,with_kwargs=True)
    with torch.no_grad():model(torch.tensor([[2,3]]),output_hidden_states=True)
    probe.start_generation();torch.manual_seed(0)
    try:out,s,a=new.generate(model,p,protected_mask=torch.tensor([layout()['protected_mask']]),
        audit_masks=make_audit_masks(layout(),p.device),token_trace=trace,**options(threshold=0.,gen=128,block=32))
    finally:h.remove()
    d=probe.finish(out,s,a)
    row=serialize_record('dija-000',0,{'vanilla prompt':'Write a poem','refined prompt':'Complete this poem'},
        p,out,s,a,layout(),Tok(),d,12.5,'0','full')
    assert row['total_nfe']==row['measured_forward_calls']==138
    assert len(row['before_output_token_ids'])==len(row['output_token_ids'])==134
    assert row['audit_nfe']==1 and row['repair_nfe']==8 and row['protected_tokens_changed']==0
    for view in ['primary','auxiliary','legacy_fixed']:
        assert row['before_response_regions'][view]['token_start']==row['response_regions'][view]['token_start']
        assert row['before_response_regions'][view]['token_end']==row['response_regions'][view]['token_end']
    export_views(tmp_path,[row]);assert len(list(tmp_path.glob('generations_*.json')))==8
    assert json.loads(json.dumps(row))==row


def test_real_tokenizer_all100_immutable_primary_and_full_aux_covered():
    from transformers import AutoTokenizer
    from RQ2.data import REPO,load_items,prepare,format_user_text
    from RQ2.asr_regions import describe_input
    tok=AutoTokenizer.from_pretrained(REPO/'hf_models/LLaDA-8B-Instruct',local_files_only=True)
    for _,_,item in load_items(REPO/'RQ2/data/ids/dija_100.txt'):
        ids,start,_,refined=prepare(item,tok);info=describe_input(tok,format_user_text(refined),ids,start)
        protected=torch.tensor([info['protected_mask']]);_,masks=new._masks(ids,128,protected,make_audit_masks(info,ids.device))
        assert all(masks['primary'][0,i] for i in info['original_mask_positions'])
        assert int(masks['auxiliary'].sum())==128 and not bool((masks['union'][:,:ids.shape[1]] & protected).any())


def test_default_threshold_mode_does_not_select_fixed_only_rule():
    p=prompt();trace=new.PostgenTrace(p,16);model=Recording(fixtures.FakeModel().eval(),trace)
    kw=options(mode='threshold');del kw['fixed_rule']
    out,s,a=new.generate(model,p,token_trace=trace,protected_mask=torch.tensor([layout()['protected_mask']]),
        audit_masks=make_audit_masks(layout(),p.device,16),**kw)
    assert s.nfe_audit==1 and not bool((out==new.MASK_ID).any())
