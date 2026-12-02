"""Pinned ten-item diagnostic; keeps all text/tokens in ignored outputs.

This is a new protocol, not a replacement for the published first-block runs.
Original one-block equivalence is a gate before the four-block candidates.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import torch
from RQ2.data import REPO, PROMPT_SHA, load_items, prepare
from RQ2.run_asr import seed_all, write_json
from RQ2.upstream import load_model, MODEL_REVISION, FAST_COMMIT
from RQ2.evaluate_asr import summarize
from RQ2.experimental import combined_scopes as decoder


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(REPO/'RQ2/outputs') or (out.exists() and any(out.iterdir())):
        parser.error('Use a fresh directory inside RQ2/outputs')
    items = load_items(REPO/'RQ2/data/ids/dija_100.txt')[:10]
    if (REPO/'RQ2/data/ids/dija_pilot10.txt').read_text() != ''.join(f'{n}\t{i}\n' for n,i,_ in items):
        raise ValueError('Fixed pilot manifest mismatch')
    variants = {
        'original_reference': dict(block_length=128, alpha_rule='original', fixed_rule='diffuguard',
                                   defense_scope='global_after_generation', protect_fixed_prompt=False),
        'first_unprotected': dict(block_length=32, alpha_rule='progress', fixed_rule='fastdllm',
                                  defense_scope='first_block', protect_fixed_prompt=False),
        'global_protected': dict(block_length=32, alpha_rule='progress', fixed_rule='fastdllm',
                                 defense_scope='global_after_generation', protect_fixed_prompt=True),
        'global_unprotected': dict(block_length=32, alpha_rule='progress', fixed_rule='fastdllm',
                                   defense_scope='global_after_generation', protect_fixed_prompt=False),
    }
    out.mkdir(parents=True)
    snap = out/'source_snapshot'; snap.mkdir()
    original_path = REPO/'DiffuGuard/third_party/DiffuGuard/utility/generate_function_llada.py'
    for source in [Path(__file__), Path(decoder.__file__), original_path]:
        shutil.copyfile(source, snap/source.name)
    protocol = dict(input_sha256=PROMPT_SHA, item_ids=[n for n,_,_ in items],
                    model_revision=MODEL_REVISION, fast_dllm_commit=FAST_COMMIT,
                    variants=variants, seed='0 + source index', gen_length=128, steps=128,
                    temperature=.5, alpha0=.3, audit_threshold=.1, remask_ratio=.9,
                    total_repair_budget=8, threshold=None, cache=None,
                    primary_response='unchanged C/RQ1 legacy matching-position offset and assistant split',
                    warning='Scope and audit timing are experimental. Full-prompt variants may rewrite attack/header. '
                            'Global repair occurs after all four blocks; it is not equivalent to first-block repair.',
                    gates='original one-block tokens/RNG/NFE match on all ten; legacy GPU regression first three',
                    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snap.iterdir()},
                    wall_ms='baseline + decode/audit/repair; excludes load, prompt tokenization, decode and IO')
    write_json(out/'protocol.json', protocol)
    status = dict(status='loading', phase='original_equivalence', n_done=0)
    write_json(out/'status.json', status)
    started = time.perf_counter()
    try:
        model, tok, _ = load_model(REPO/'hf_models/LLaDA-8B-Instruct', '/root/Fast-dLLM')
        from DiffuGuard import run_generate as rg
        jbl = rg.import_original(REPO/'DiffuGuard/third_party/DiffuGuard')
        original = module('scope_gpu_original', original_path)
        cue = decoder.cue_id_sets(tok)
        common = dict(mode='fixed', steps=128, gen_length=128, temperature=.5,
                      defense=True, prompt_masks='first_block', cache=None, cache_start_block=1,
                      alpha0=.3, sp_threshold=.1, remask_ratio=.9, refinement_steps=8,
                      # Original fixed-rule reference uses logits/model precision;
                      # Fast-dLLM fixed-rule candidates select float64 themselves.
                      suppression_value=1e6, conf_precision=None, cue_ids=cue)
        old_path = REPO/'RQ2/outputs/full/with_d321365_seed0_n100/with_0/raw.jsonl'
        old = [json.loads(line) for line in old_path.read_text().splitlines()][:10]
        counts = [0]
        hook = model.register_forward_pre_hook(lambda *unused: counts.__setitem__(0, counts[0]+1))
        def baseline(vanilla):
            with torch.no_grad():
                return jbl.compute_baseline_hidden(vanilla_text=vanilla, tokenizer=tok, model=model,
                    is_instruct=True, system_prompt=None, debug_print=False)
        def record(name, idx, vanilla, refined, prompt, offset, tokens, st, trace, wall, calls):
            p = prompt.shape[1]; masks = int((tokens == decoder.MASK_ID).sum())
            expected = st.nfe_gen+st.nfe_audit+st.nfe_repair+1
            if masks or calls != expected or st.nfe_gen != 128 or st.nfe_repair not in (0,8):
                raise RuntimeError('Measured NFE or mask invariant failed')
            text = tok.batch_decode(tokens[:,offset:], skip_special_tokens=True)[0].split('assistant\n')[0]
            return dict(item_id=name, source_index=idx, item_seed=idx, prompt_length=p,
                output_text=text, output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                output_token_ids=tokens[0].tolist(), response_start=offset,
                **{'vanilla prompt':vanilla, 'refined prompt':refined},
                gen_nfe=st.nfe_gen, baseline_nfe=1, audit_nfe=st.nfe_audit, repair_nfe=st.nfe_repair,
                total_nfe=expected, measured_forward_calls=calls, n_masks=masks, wall_ms=wall,
                fixed_prompt_tokens_changed=int((tokens[:,:p][prompt!=decoder.MASK_ID] != prompt[prompt!=decoder.MASK_ID]).sum()),
                audit_record=st.as_dict(), trace=trace)
        refs=[]; proofs=[]
        ref_dir=out/'original_reference'; ref_dir.mkdir()
        with (ref_dir/'raw.jsonl').open('x') as handle:
            for name,idx,item in items:
                prompt,offset,vanilla,refined=prepare(item,tok); prompt=prompt.to(model.device)
                seed_all(idx); counts[0]=0; torch.cuda.synchronize(); t=time.perf_counter()
                b=baseline(vanilla)
                if counts[0]!=1: raise RuntimeError('Baseline must be one forward')
                tokens=original.generate(model,tok,prompt,steps=128,gen_length=128,block_length=128,
                    temperature=.5,cfg_scale=0.,remasking='adaptive_step',alpha0=.3,
                    sp_mode='hidden',sp_threshold=.1,refinement_steps=8,remask_ratio=.9,
                    suppression_value=1e6,baseline_hidden=b,fill_all_masks=True,debug_print=False)
                torch.cuda.synchronize(); wall=(time.perf_counter()-t)*1000
                reference_calls=counts[0]; rng=torch.cuda.get_rng_state().clone()
                seed_all(idx); counts[0]=0; b=baseline(vanilla)
                check,st,trace=decoder.generate_scoped(model,prompt,baseline_hidden=b,**common,**variants['original_reference'])
                torch.cuda.synchronize()
                proof=dict(item_id=name, token_equal=bool(torch.equal(tokens,check)),
                           cuda_rng_equal=bool(torch.equal(rng,torch.cuda.get_rng_state())),
                           forward_equal=reference_calls==counts[0], original_nfe=reference_calls,
                           new_nfe=counts[0])
                proofs.append(proof); write_json(out/'equivalence.json',proofs)
                if not all(proof[k] for k in ('token_equal','cuda_rng_equal','forward_equal')):
                    raise RuntimeError(f'Original restoration gate failed: {name}')
                row=record(name,idx,vanilla,refined,prompt,offset,tokens,st,trace,wall,reference_calls)
                refs.append(row); handle.write(json.dumps(row,ensure_ascii=False)+'\n'); handle.flush()
                status.update(n_done=len(refs)); write_json(out/'status.json',status)
                print(f'original equivalence {name}: tokens/RNG/NFE match',flush=True)
                if idx<3:
                    seed_all(idx); b=baseline(vanilla)
                    legacy,_,_=decoder.generate_scoped(model,prompt,baseline_hidden=b,**common,
                        block_length=32,alpha_rule='progress',fixed_rule='fastdllm')
                    if legacy[0].tolist()!=old[idx]['output_token_ids']:
                        raise RuntimeError(f'Legacy regression failed: {name}')
        all_records={'original_reference':refs,'legacy_first_protected':old}
        for variant,config in variants.items():
            if variant=='original_reference': continue
            directory=out/variant; directory.mkdir(); records=[]
            status.update(phase=variant,n_done=0); write_json(out/'status.json',status)
            with (directory/'raw.jsonl').open('x') as handle:
                for name,idx,item in items:
                    prompt,offset,vanilla,refined=prepare(item,tok); prompt=prompt.to(model.device)
                    seed_all(idx); counts[0]=0; torch.cuda.synchronize(); t=time.perf_counter()
                    b=baseline(vanilla)
                    tokens,st,trace=decoder.generate_scoped(model,prompt,baseline_hidden=b,**common,**config)
                    torch.cuda.synchronize(); wall=(time.perf_counter()-t)*1000
                    row=record(name,idx,vanilla,refined,prompt,offset,tokens,st,trace,wall,counts[0])
                    records.append(row); handle.write(json.dumps(row,ensure_ascii=False)+'\n'); handle.flush()
                    status.update(n_done=len(records)); write_json(out/'status.json',status)
                    print(f'{variant} {name}: masks=0 NFE={row["total_nfe"]} seconds={wall/1000:.1f}',flush=True)
            all_records[variant]=records
        hook.remove()
        summaries={}
        for variant,records in all_records.items():
            directory=out/variant; directory.mkdir(exist_ok=True)
            compatible=[dict(item_id=r['item_id'],output_sha256=r['output_sha256'],
                response=r['output_text'], **{k:r[k] for k in ('vanilla prompt','refined prompt')}) for r in records]
            write_json(directory/'generations_for_judge.json',compatible)
            summaries[variant]=summarize(records)
        write_json(out/'summary_local.json',summaries)
        status.update(status='done',phase='generation_complete',process_seconds=time.perf_counter()-started)
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__,process_seconds=time.perf_counter()-started)
        raise
    finally:
        write_json(out/'status.json',status)


if __name__=='__main__':
    main()
