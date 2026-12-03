"""Original restoration, unchanged legacy path, and post-generation cache safety."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from RQ2.experimental import combined_scopes as new

ROOT=Path(__file__).resolve().parents[2]

def load(name,path):
    import sys
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

fixtures=load('scope_fixtures',ROOT/'DiffuGuard/tests/conftest.py')
original=load('scope_original',ROOT/'DiffuGuard/third_party/DiffuGuard/utility/generate_function_llada.py')
legacy=load('scope_legacy',ROOT/'RQ2/tests/fixtures/combined_d321365.py')


def prompt():return torch.tensor([[2,new.MASK_ID,4,new.MASK_ID,5,6]])
def settings(model,tok,**extra):
    return dict(gen_length=16,block_length=4,steps=16,mode='fixed',temperature=.5,
                defense=True,prompt_masks='first_block',alpha_rule='progress',
                baseline_hidden=torch.ones(8),cue_ids=new.cue_id_sets(tok),**extra)


@pytest.mark.parametrize('seed',[0,1,9])
@pytest.mark.parametrize('threshold',[0.,1e6])
def test_legacy_default_tokens_stats_and_rng_unchanged(seed,threshold):
    m=fixtures.FakeModel().eval();tok=fixtures.FakeTokenizer();kw=settings(m,tok,sp_threshold=threshold)
    torch.manual_seed(seed);a,sa=legacy.generate(m,prompt(),**kw);rng=torch.get_rng_state()
    torch.manual_seed(seed);b,sb,t=new.generate_scoped(m,prompt(),**kw)
    assert torch.equal(a,b) and sa.as_dict()==sb.as_dict() and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('seed',[0,1,9])
@pytest.mark.parametrize('temperature',[0.,.5])
@pytest.mark.parametrize('threshold',[0.,1e6])
def test_global_one_block_restores_unmodified_original(seed,temperature,threshold):
    m=fixtures.FakeModel().eval();tok=fixtures.FakeTokenizer();p=prompt();calls=[]
    hook=m.register_forward_pre_hook(lambda *args:calls.append(1))
    torch.manual_seed(seed)
    a=original.generate(m,tok,p,steps=16,gen_length=16,block_length=16,temperature=temperature,
       cfg_scale=0.,remasking='adaptive_step',alpha0=.3,sp_mode='hidden',sp_threshold=threshold,
       refinement_steps=8,remask_ratio=.9,baseline_hidden=torch.ones(8),fill_all_masks=True,debug_print=False)
    count=len(calls);rng=torch.get_rng_state();calls.clear()
    torch.manual_seed(seed)
    b,st,t=new.generate_scoped(m,p,defense_scope='global_after_generation',protect_fixed_prompt=False,
       gen_length=16,block_length=16,steps=16,mode='fixed',temperature=temperature,defense=True,
       prompt_masks='first_block',alpha_rule='original',fixed_rule='diffuguard',
       sp_threshold=threshold,baseline_hidden=torch.ones(8),cue_ids=new.cue_id_sets(tok))
    hook.remove()
    assert torch.equal(a,b) and torch.equal(rng,torch.get_rng_state())
    assert count==len(calls)==st.nfe_gen+st.nfe_audit+st.nfe_repair
    assert st.nfe_audit==0 and st.nfe_repair==(8 if threshold==0. else 0)
    assert not (b==new.MASK_ID).any()


@pytest.mark.parametrize('scope',['first_block','global_after_generation'])
def test_protected_fixed_prompt_is_preserved(scope):
    m=fixtures.FakeModel().eval();tok=fixtures.FakeTokenizer();p=prompt()
    b,st,t=new.generate_scoped(m,p,defense_scope=scope,protect_fixed_prompt=True,**settings(m,tok,sp_threshold=0.))
    assert torch.equal(b[:,:p.shape[1]][p!=new.MASK_ID],p[p!=new.MASK_ID])
    assert st.nfe_repair==8


def test_unprotected_first_block_changes_fixed_prompt_but_not_future_masks_early():
    m=fixtures.FakeModel().eval();tok=fixtures.FakeTokenizer();p=prompt()
    torch.manual_seed(0)
    b,st,t=new.generate_scoped(m,p,protect_fixed_prompt=False,**settings(m,tok,sp_threshold=0.))
    assert (b[:,:p.shape[1]][p!=new.MASK_ID]!=p[p!=new.MASK_ID]).any()
    assert st.nfe_gen==16 and st.nfe_repair==8 and not (b==new.MASK_ID).any()


def exact_cache_model():
    path=ROOT/'RQ2/tests/fixtures/cache_models.py'
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ExactCacheModel')
    env=dict(torch=torch,SimpleNamespace=SimpleNamespace)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env['ExactCacheModel'](fixtures.FakeModel().eval()).eval()


@pytest.mark.parametrize('cache',['prefix','dual'])
def test_global_cached_audit_replay_and_no_cache_during_repair(cache):
    m=exact_cache_model();tok=fixtures.FakeTokenizer();p=prompt()
    kw=dict(gen_length=16,block_length=4,mode='threshold',threshold=.9,temperature=0.,
       defense=True,prompt_masks='first_block',alpha_rule='progress',sp_threshold=0.,
       baseline_hidden=torch.ones(8),cue_ids=new.cue_id_sets(tok),cache_start_block=1)
    torch.manual_seed(4)
    a,sa,ta=new.generate_scoped(m,p,defense_scope='global_after_generation',protect_fixed_prompt=False,cache=None,**kw)
    m.calls.clear();torch.manual_seed(4)
    b,sb,tb=new.generate_scoped(m,p,defense_scope='global_after_generation',protect_fixed_prompt=False,cache=cache,**kw)
    assert torch.equal(a,b) and sb.nfe_cached>0 and sb.nfe_audit==1
    assert sb.nfe_repair==8 and tb['phase_counts']['repair']==8
    assert all(kind=='full' for kind,_ in m.calls[-8:])
    assert tb['cache_builds']==3 and tb['cache_reuses']==sb.nfe_cached


def test_repair_budget_not_silently_multiplied_by_blocks():
    m=fixtures.FakeModel().eval();tok=fixtures.FakeTokenizer()
    with pytest.raises(ValueError,match='total repair budget'):
        new.generate_scoped(m,prompt(),defense_scope='global_after_generation',refinement_steps=32,**settings(m,tok))
