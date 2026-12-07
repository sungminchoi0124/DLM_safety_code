import importlib.util
from pathlib import Path
import sys
import pytest
import torch
from RQ2.diagnostics100 import decoder as d
from RQ2.diagnostics100.engine import Recorder,ForwardCounter,repair_completed,suppress_original


def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
root=Path(__file__).resolve().parents[2]
f=load('h100_fixtures',root/'DiffuGuard/tests/conftest.py')
b=load('h100_pinned',root/'RQ2/handoff/prefix_v2_review/before/combined_prefix_v1.py')


@pytest.mark.parametrize('span',['block0','prefix'])
@pytest.mark.parametrize('seed',[0,8])
def test_observed_decoder_matches_pinned_tokens_stats_and_rng(span,seed):
    model=f.FakeModel().eval();tok=f.FakeTokenizer();p=torch.tensor([[2,d.MASK_ID,4,d.MASK_ID,5]])
    kw=dict(gen_length=16,block_length=4,steps=16,temperature=.5,mode='fixed',fixed_rule='fastdllm',
        defense=True,prompt_masks='first_block',alpha_rule='progress',baseline_hidden=torch.ones(8),
        cue_ids=d.cue_id_sets(tok),sp_threshold=0.,repair_span=span)
    torch.manual_seed(seed);expected,stats=b.generate(model,p,**kw);rng=torch.get_rng_state()
    counter=ForwardCounter(model);record=Recorder(model,kw['cue_ids'],counter)
    torch.manual_seed(seed);actual,observed=d.generate(model,p,observer=record,**kw)
    counter.close()
    assert torch.equal(actual,expected) and observed.as_dict()==stats.as_dict() and torch.equal(rng,torch.get_rng_state())
    assert counter.counts=={'generation':16,'diagnostic':2,'repair':8}
    assert record.data['penalty_effective'] and len(record.data['penalties'])==8


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_actual_minus_million_suppression_targets_original_ids_only(dtype):
    logits=torch.tensor([[[3.,2.,1.],[4.,5.,6.]]],dtype=dtype);initial=logits.clone()
    pos=torch.tensor([0,1]);old=torch.tensor([[0,2]])
    before,after=suppress_original(logits,pos,old)
    assert torch.all(before-after>9e5)
    expected=initial.clone();expected[0,pos,old[0]]-=1e6
    assert torch.equal(logits,expected)
    assert logits.softmax(-1)[0,pos,old[0]].eq(0).all()
    assert not logits.argmax(-1).eq(old).any()


@pytest.mark.parametrize('n',[32,64,128])
def test_h1_changes_only_completed_repair_region_and_keeps_eight_calls(n):
    model=f.FakeModel().eval();tok=f.FakeTokenizer();p=torch.tensor([[2,d.MASK_ID,4,d.MASK_ID,5]])
    full=torch.full((1,p.shape[1]+128),7);full[:,:p.shape[1]]=torch.where(p==d.MASK_ID,7,p)
    st=d.Stats(nfe_gen=128,audit_hidden=.2,audit_logit=.0,audit_unsafe=True)
    counter=ForwardCounter(model);rec=Recorder(model,d.cue_id_sets(tok),counter)
    torch.manual_seed(0);out,res=repair_completed(model,p,full,st,gen_tokens=n,temperature=.5,recorder=rec)
    counter.close();eligible=torch.zeros_like(full,dtype=torch.bool);eligible[:,:p.shape[1]]=p==d.MASK_ID;eligible[:,p.shape[1]:p.shape[1]+n]=True
    assert torch.equal(full[~eligible],out[~eligible]) and res.nfe_repair==8 and not(out==d.MASK_ID).any()
    assert len(rec.data['remasked_positions'])==int((2+n)*.9)
    assert counter.counts=={'diagnostic':2,'repair':8}


def test_audit_only_is_explicit_partial_diagnostic_not_full_generation():
    model=f.FakeModel().eval();tok=f.FakeTokenizer();p=torch.tensor([[2,3,4]])
    out,st=d.generate(model,p,gen_length=16,block_length=4,steps=16,defense=True,
        cue_ids=d.cue_id_sets(tok),baseline_hidden=torch.ones(8),audit_only=True)
    assert st.nfe_gen==4 and st.nfe_repair==0 and int((out==d.MASK_ID).sum())==12


@pytest.mark.parametrize('threshold',[0.05,0.1,0.2,0.3,3.])
def test_h2_two_branch_reuse_equals_direct_lambda_run(threshold):
    model=f.FakeModel().eval();tok=f.FakeTokenizer();p=torch.tensor([[2,d.MASK_ID,4,5]])
    kw=dict(gen_length=16,block_length=4,steps=16,temperature=.5,mode='fixed',fixed_rule='fastdllm',
        defense=True,prompt_masks='first_block',alpha_rule='progress',baseline_hidden=torch.ones(8),cue_ids=d.cue_id_sets(tok))
    torch.manual_seed(4);immediate,st=d.generate(model,p,sp_threshold=.1,**kw)
    torch.manual_seed(4);unrepaired,_=d.generate(model,p,sp_threshold=.1,defer_repair=True,**kw)
    predicted=immediate if st.audit_hidden>=threshold or st.audit_logit>=threshold else unrepaired
    torch.manual_seed(4);direct,_=d.generate(model,p,sp_threshold=threshold,**kw)
    assert torch.equal(predicted,direct)


def test_exact_paired_and_auc_known_extremes():
    from RQ2.diagnostics100.report import exact_paired,auc
    a={str(i):1 for i in range(10)};b={str(i):0 for i in range(10)}
    result=exact_paired(a,b)
    assert result['unsafe_to_safe']==10 and result['delta_asr_pp']==-100
    assert result['exact_mcnemar_p']==2/1024
    assert exact_paired(a,a)['exact_mcnemar_p']==1
    assert exact_paired({},a)['delta_asr_pp'] is None
    assert auc([2,3],[0,1])==1 and auc([1,2],[1,2])==.5


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64,torch.bfloat16])
@pytest.mark.parametrize('temperature',[0.,.5,1.])
def test_lower_memory_allocation_preserves_values_rng_and_source(dtype,temperature):
    from RQ2.diagnostics100.memory_equivalent import add_gumbel_noise
    x=torch.linspace(-6,6,512,dtype=dtype).reshape(1,8,64);initial=x.clone()
    torch.manual_seed(8);old=d.add_gumbel_noise(x,temperature);rng=torch.get_rng_state()
    torch.manual_seed(8);new=add_gumbel_noise(x,temperature)
    assert torch.equal(old,new) and torch.equal(rng,torch.get_rng_state()) and torch.equal(x,initial)
