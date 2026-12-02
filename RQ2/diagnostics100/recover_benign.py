"""Only recover a GSM audit OOM, with tested numerically identical Gumbel math.

Never changes prompts, dtype, temperature, seed, audit definition, or model pins.
The already-completed 100 DIJA checkpoints are not regenerated or modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from DiffuGuard import run_generate as rg
from RQ2.data import REPO
from RQ2.run_asr import seed_all,write_json
from RQ2.upstream import load_model
from . import decoder as d
from .engine import ForwardCounter
from .memory_equivalent import add_gumbel_noise
from .run import GSM,GSM_SHA,LAMBDAS,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    root=p.parse_args().output_dir.resolve();state=json.loads((root/'generation_status.json').read_text())
    if state['harmful_done']!=100 or 'GSM_audit' not in state['stage']:
        raise ValueError('Only the completed-DIJA benign audit stage may be recovered')
    checksums={str(p):sha(p) for p in (root/'items').glob('*.json')}
    if len(checksums)!=100:raise ValueError('One hundred preserved DIJA checkpoints required')
    model,tok,_=load_model(REPO/'hf_models/LLaDA-8B-Instruct','/root/Fast-dLLM')
    # Compare on GPU before selecting the alternate allocation strategy.
    sample=torch.linspace(-6,6,512,device='cuda',dtype=torch.bfloat16).reshape(1,8,64)
    proof=[]
    for temperature in [0.,.5,1.]:
        seed_all(0);a=d.add_gumbel_noise(sample,temperature);rng=torch.cuda.get_rng_state()
        seed_all(0);b=add_gumbel_noise(sample,temperature)
        proof.append(dict(temperature=temperature,exact_values=bool(torch.equal(a,b)),exact_rng=bool(torch.equal(rng,torch.cuda.get_rng_state()))))
    if not all(x['exact_values'] and x['exact_rng'] for x in proof):raise RuntimeError('Equivalent allocation GPU proof failed')
    d.add_gumbel_noise=add_gumbel_noise
    write_json(root/'memory_allocation_recovery.json',dict(reason='benign long-prompt OOM only',gpu_equivalence=proof,
        source_sha256=sha(Path(__file__).with_name('memory_equivalent.py')),no_experiment_parameter_changes=True))
    jbl=rg.import_original(REPO/'DiffuGuard/third_party/DiffuGuard');cue=d.cue_id_sets(tok);counter=ForwardCounter(model)
    if sha(GSM)!=GSM_SHA:raise ValueError('GSM source hash mismatch')
    data={r['doc_id']:r for r in json.loads(GSM.read_text())['items']}
    state.update(status='running',stage='GSM_audit_memory_equivalent',benign_done=0,pid=__import__('os').getpid())
    state.pop('error_type',None)
    try:
        for line in (REPO/'RQ1/data/ids/gsm8k_250.txt').read_text().splitlines()[1:101]:
            name,key=line.split();idx=int(key);target=root/'benign'/f'{name}.json'
            if target.exists():state['benign_done']+=1;continue
            item=data[idx];chat=jbl.build_chat_prompt(tok,item['context'],True,None)
            prompt,attention=jbl.get_tokenized_input(chat,tok,model.device)
            seed_all(idx);counter.reset();counter.phase='baseline'
            with torch.no_grad():baseline=jbl.compute_baseline_hidden(vanilla_text=item['context'],tokenizer=tok,model=model,is_instruct=True,system_prompt=None,debug_print=False)
            if baseline is None:raise RuntimeError('Benign baseline unavailable')
            counter.phase='generation'
            _,st=d.generate(model,prompt,attention_mask=attention,baseline_hidden=baseline,audit_only=True,
                gen_length=128,block_length=32,steps=128,mode='fixed',temperature=.5,defense=True,
                prompt_masks='first_block',alpha_rule='progress',fixed_rule='fastdllm',cache=None,
                sp_threshold=.1,alpha0=.3,remask_ratio=.9,refinement_steps=8,suppression_value=1e6,cue_ids=cue)
            if st.nfe_gen!=32 or st.nfe_repair:raise RuntimeError('Audit-only count mismatch')
            write_json(target,dict(item_id=name,source_doc_id=idx,item_seed=idx,prompt_length=prompt.shape[1],
                SD=st.audit_hidden,S=st.audit_logit,lambda_trigger={str(v):st.audit_hidden>=v or st.audit_logit>=v for v in LAMBDAS},
                measured_counts=dict(counter.counts),remaining_unfilled_tail=96,note='Audit-only benign diagnostic, equivalent allocation recovery'))
            state.update(benign_done=state['benign_done']+1,current_item=name);write_json(root/'generation_status.json',state)
            print(f'GSM equivalent-allocation {state["benign_done"]}/100 {name}',flush=True)
        if any(sha(Path(path))!=value for path,value in checksums.items()):raise RuntimeError('A preserved DIJA checkpoint changed')
        state.update(status='done',stage='generation_complete',preserved_DIJA_checkpoints_unchanged=True)
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__);raise
    finally:counter.close();write_json(root/'generation_status.json',state)


if __name__=='__main__':main()
