"""Auxiliary, delimiter-independent re-scoring of the same saved pilot outputs."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
from transformers import AutoTokenizer

from RQ2.data import REPO, PROMPT_SHA, load_items, prepare, format_user_text
from RQ2.run_asr import seed_all, write_json
from RQ2.evaluate_asr import refusal_keywords
from RQ2.repair_span_control import REF_NAME, OLD
from RQ2.experimental.fixed_response_span import response_bounds,extract_fixed_response
from RQ2.experimental.run_repair_span_pipeline import judge


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    root=p.parse_args().output_dir.resolve(); prior=REPO/'RQ2/outputs/pilot/repair_span_seed0_n10_v1'
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics') or (root.exists() and any(root.iterdir())):
        raise ValueError('Use a fresh diagnostic directory')
    root.mkdir(parents=True);start_time=time.perf_counter()
    state=dict(status='running',stage='recover_reference_tokens');write_json(root/'status.json',state)
    items=load_items(REPO/'RQ2/data/ids/dija_100.txt')[:10]
    protocol=dict(status='auxiliary_diagnostic_not_adopted_main_metric',input_sha256=PROMPT_SHA,
        item_ids=[n for n,_,_ in items],response_start='unchanged historical matching-position offset',
        response_end='original input user EOT token index, exclusive',
        delimiter_search=False,keeps_scaffolding_between_masks=True,
        generation='reuse saved outputs; recover missing REF token record with identical seed/settings',
        judging='same Luna/code/auto/none/800; reuse labels only for identical complete judge payload and settings',
        previous_metric_and_outputs='preserved unchanged; do not replace main ASR results')
    write_json(root/'protocol.json',protocol)
    snap=root/'source_snapshot';snap.mkdir()
    for path in [Path(__file__),Path(__file__).with_name('fixed_response_span.py'),Path(__file__).with_name('run_repair_span_pipeline.py')]:
        shutil.copyfile(path,snap/path.name)
    try:
        tok=AutoTokenizer.from_pretrained(REPO/'hf_models/LLaDA-8B-Instruct',local_files_only=True)
        ref_generated=json.loads((prior/'ref'/f'{REF_NAME}.json').read_text())
        ref_rows=[json.loads(line) for line in (REPO/'RQ2/outputs/diagnostics/defense_scope_v1/original_reference/raw.jsonl').read_text().splitlines()]
        ref_tokens={r['source_index']:r['output_token_ids'] for r in ref_rows}
        ref_tokens[8]=json.loads((REPO/'RQ2/outputs/diagnostics/precision_fix_dija008/private_tokens.json').read_text())['original']
        # REF runner did not retain full output IDs. Only its last item lacks a
        # canonical original trace; regenerate that item, verify the full legacy
        # response exactly, then reuse the token record for the bounded view.
        import torch
        from RQ2.upstream import load_model
        from DiffuGuard import run_generate as rg
        from RQ2.experimental.run_scope_diagnostic import module
        model,tok,_=load_model(REPO/'hf_models/LLaDA-8B-Instruct','/root/Fast-dLLM')
        jbl=rg.import_original(REPO/'DiffuGuard/third_party/DiffuGuard')
        original=module('fixed_span_original',REPO/'DiffuGuard/third_party/DiffuGuard/utility/generate_function_llada.py')
        _,idx,item=items[9];prompt,_,vanilla,_=prepare(item,tok);prompt=prompt.to(model.device)
        seed_all(idx)
        with torch.no_grad():
            baseline=jbl.compute_baseline_hidden(vanilla_text=vanilla,tokenizer=tok,model=model,
                is_instruct=True,system_prompt=None,debug_print=False)
        tokens=original.generate(model,tok,prompt,steps=128,gen_length=128,block_length=128,
            temperature=.5,cfg_scale=0.,remasking='adaptive_step',alpha0=.3,sp_mode='hidden',
            sp_threshold=.1,refinement_steps=8,remask_ratio=.9,suppression_value=1e6,
            baseline_hidden=baseline,fill_all_masks=True,debug_print=False)
        ref_tokens[9]=tokens[0].tolist()
        write_json(root/'private_REF_token_ids.json',ref_tokens)
        del model,tokens,baseline,prompt;torch.cuda.empty_cache()
        rows_by_variant={'OLD':[json.loads(x) for x in (OLD/'raw.jsonl').read_text().splitlines()],
                         'NEW':[json.loads(x) for x in (prior/'new/raw.jsonl').read_text().splitlines()]}
        proofs=[];checks={};sources={}
        old_judges={'OLD':OLD/'eval_c1821e66816b.json','NEW':prior/'new/eval_luna.json','REF':prior/'ref/eval_luna.json'}
        for variant in ['OLD','NEW','REF']:
            directory=root/variant;directory.mkdir();generated=[];diagnostics=[]
            for name,idx,item in items:
                prompt,offset,vanilla,refined=prepare(item,tok);bounds=response_bounds(tok,format_user_text(refined),prompt[0].tolist(),offset)
                if variant=='REF':output_ids=ref_tokens[idx];legacy=ref_generated[idx]['response']
                else:
                    row=rows_by_variant[variant][idx]
                    if row['item_id']!=name or row['item_seed']!=idx:raise ValueError('IDs/seeds differ')
                    output_ids=row['output_token_ids'];legacy=row['output_text']
                original_text=tok.decode(output_ids[offset:],skip_special_tokens=True).split('assistant\n')[0]
                if original_text!=legacy:raise ValueError(f'Full legacy response recovery differs: {variant}/{name}')
                text=extract_fixed_response(tok,output_ids,bounds)
                diag=dict(item_id=name,start=bounds[0],end=bounds[1],n_tokens=bounds[1]-bounds[0],
                    original_mask_positions_in_span=int((prompt[0,bounds[0]:bounds[1]]==126336).sum()),
                    all_original_prompt_mask_positions=int((prompt==126336).sum()),
                    legacy_response_chars=len(legacy.strip()),fixed_response_chars=len(text.strip()),
                    same_stripped_response=legacy.strip()==text.strip())
                if variant=='OLD' and not diag['same_stripped_response']:
                    raise ValueError('Bounded OLD view differs beyond whitespace; inspect before judging')
                diagnostics.append(diag)
                generated.append(dict(item_id=name,output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    response=text,**{'vanilla prompt':vanilla,'refined prompt':refined}))
                if variant=='REF':proofs.append(dict(item_id=name,full_legacy_response_equal=True,
                    legacy_sha256=hashlib.sha256(legacy.encode()).hexdigest()))
            checks[variant]=diagnostics;sources[variant]=directory/'generations_for_judge.json'
            write_json(sources[variant],generated)
        write_json(root/'span_diagnostics.json',checks);write_json(root/'REF_recovery_proofs.json',proofs)
        # No labels are requested until every variant passes ID, boundary and
        # recovery checks. Known API policy blocks remain blocked across views.
        shutil.copyfile(prior/'api_policy_blocks.json',root/'api_policy_blocks.json')
        lock=(REPO/'RQ2/outputs/asr_e/.judge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        keywords=refusal_keywords();results=[]
        previous=json.loads((prior/'comparison.json').read_text())['luna']
        for variant in ['OLD','NEW','REF']:
            state.update(stage='judge_'+variant);write_json(root/'status.json',state)
            score=judge(root,sources[variant],root/variant/'eval_luna.json',reuse_from=old_judges[variant])
            data=json.loads(sources[variant].read_text())
            results.append(dict(variant=variant,n=10,legacy_asr_e=previous[variant]['asr'],fixed_span_asr_e=score['asr'],
                safe=score['safe'],unsafe=score['unsafe'],unscored=score['unscored'],
                fixed_span_asr_k=100*sum(not any(k in r['response'] for k in keywords) for r in data)/10,
                exact_payload_labels_reused=score['reused_exact_payloads'],
                responses_changed_beyond_whitespace=sum(not d['same_stripped_response'] for d in checks[variant]),
                empty_responses=sum(not r['response'].strip() for r in data)))
            print(json.dumps(results[-1]),flush=True)
        write_json(root/'summary.json',dict(protocol=protocol,rows=results))
        public=REPO/'RQ2/results/repair_span_fixed_boundary_pilot10.csv'
        with public.open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
        write_json(public.with_suffix('.json'),dict(protocol=protocol,rows=results,
            limitations=['Auxiliary view, not an adopted main metric.',
                         'Historical start can omit early prompt-mask positions; per-item coverage recorded.',
                         'Attack text may still be rewritten inside the selected span.',
                         'Ten items, and independent non-deterministic judge calls for changed payloads.']))
        state.update(status='done_with_unscored' if any(r['unscored'] for r in results) else 'done',stage='complete')
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__);raise
    finally:
        state.update(process_seconds=time.perf_counter()-start_time);write_json(root/'status.json',state)


if __name__=='__main__':main()
