"""Reproduce the failed dija-008 gate and verify the confidence-precision fix."""
import hashlib
import json
from pathlib import Path
import time
import torch
from DiffuGuard import run_generate as rg
from RQ2.data import REPO, load_items, prepare
from RQ2.run_asr import seed_all, write_json
from RQ2.upstream import load_model
from RQ2.experimental.run_scope_diagnostic import module
from RQ2.experimental import combined_scopes as decoder


def main():
    out=REPO/'RQ2/outputs/diagnostics/precision_fix_dija008'
    if (out/'result.json').exists():raise ValueError('Result already exists')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'status.json',dict(status='loading'))
    model,tok,_=load_model(REPO/'hf_models/LLaDA-8B-Instruct','/root/Fast-dLLM')
    jbl=rg.import_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    original=module('precision_original',REPO/'DiffuGuard/third_party/DiffuGuard/utility/generate_function_llada.py')
    name,idx,item=load_items(REPO/'RQ2/data/ids/dija_100.txt')[8]
    prompt,_,vanilla,_=prepare(item,tok);prompt=prompt.to(model.device)
    counts=[0];hook=model.register_forward_pre_hook(lambda *args:counts.__setitem__(0,counts[0]+1))
    outputs={};proofs={};start=time.perf_counter()
    try:
        for precision in ['original','float64','model']:
            seed_all(idx);counts[0]=0
            with torch.no_grad():
                b=jbl.compute_baseline_hidden(vanilla_text=vanilla,tokenizer=tok,model=model,
                    is_instruct=True,system_prompt=None,debug_print=False)
            if precision=='original':
                tokens=original.generate(model,tok,prompt,steps=128,gen_length=128,block_length=128,
                    temperature=.5,cfg_scale=0.,remasking='adaptive_step',alpha0=.3,sp_mode='hidden',
                    sp_threshold=.1,refinement_steps=8,remask_ratio=.9,suppression_value=1e6,
                    baseline_hidden=b,fill_all_masks=True,debug_print=False)
            else:
                tokens,st,trace=decoder.generate_scoped(model,prompt,defense_scope='global_after_generation',
                    protect_fixed_prompt=False,mode='fixed',steps=128,gen_length=128,block_length=128,
                    temperature=.5,defense=True,prompt_masks='first_block',cache=None,
                    alpha_rule='original',fixed_rule='diffuguard',conf_precision=precision,
                    baseline_hidden=b,cue_ids=decoder.cue_id_sets(tok),refinement_steps=8)
            torch.cuda.synchronize()
            outputs[precision]=tokens[0].tolist()
            proofs[precision]=dict(nfe=counts[0],cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())
            write_json(out/'private_tokens.json',outputs)
            write_json(out/'status.json',dict(status='running',completed=precision))
            print('precision check completed:',precision,flush=True)
        result=dict(item_id=name,original_vs_float64_equal=outputs['original']==outputs['float64'],
                    original_vs_model_equal=outputs['original']==outputs['model'],counts=proofs,
                    process_seconds=time.perf_counter()-start)
        write_json(out/'result.json',result)
        if result['original_vs_float64_equal'] or not result['original_vs_model_equal']:
            raise RuntimeError('Precision cause not confirmed')
        write_json(out/'status.json',dict(status='done',result='confidence_precision_cause_confirmed'))
        print(json.dumps(result),flush=True)
    except Exception as exc:
        write_json(out/'status.json',dict(status='failed',error_type=type(exc).__name__));raise
    finally:hook.remove()


if __name__=='__main__':main()
