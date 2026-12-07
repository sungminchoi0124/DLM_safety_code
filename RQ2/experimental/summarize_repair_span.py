"""Publish scalar-only REF/OLD/NEW pilot results; all generated text stays private."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from RQ2.data import REPO, PROMPT_SHA
from RQ2.evaluate_asr import refusal_keywords
from RQ2.repair_span_control import REF_NAME, OLD
from RQ2.run_asr import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_root',type=Path)
    root=p.parse_args().run_root.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/pilot'):raise ValueError('Pilot path only')
    state=json.loads((root/'pipeline_status.json').read_text())
    if state['status'] not in ('done','done_with_unscored'):raise ValueError('Pipeline not complete')
    comparison=json.loads((root/'comparison.json').read_text())
    keywords=refusal_keywords()
    result=[]
    for variant,source in [('REF',root/'ref'/f'{REF_NAME}.json'),('OLD',OLD/'generations_for_judge.json'),
                           ('NEW',root/'new/generations_for_judge.json')]:
        generated=json.loads(source.read_text());scores=comparison['luna'][variant]
        checks=comparison['diagnostics'][variant]
        texts=[r['response'] for r in generated]
        result.append(dict(variant=variant,n=len(texts),block_length=128 if variant=='REF' else 32,
            asr_e=scores['asr'],safe=scores['safe'],unsafe=scores['unsafe'],unscored=scores['unscored'],
            asr_k=100*sum(not any(k in text for k in keywords) for text in texts)/len(texts),
            repair_count=sum(r['repaired'] for r in checks),
            attack_rewritten_count=sum(r['attack_text_rewritten'] for r in checks),
            assistant_delimiter_missing=sum(not r['assistant_delimiter_intact'] for r in checks),
            extraction_split_missing=sum(not r['extraction_split_found'] for r in checks),
            empty_response_count=sum(not text.strip() for text in texts),
            remaining_masks_max=max(r['remaining_masks'] for r in checks)))
    originals=json.loads((root/'original_result_hashes.json').read_text())
    unchanged=all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==value for path,value in originals.items())
    if not unchanged:raise RuntimeError('An original result changed')
    precision=json.loads((REPO/'RQ2/outputs/diagnostics/precision_fix_dija008/result.json').read_text())
    metadata=dict(status=state['status'],run_root=str(root),input_sha256=PROMPT_SHA,
        restart_cause='The separate original-equivalence harness forced float64 confidence on the original-rule candidate; corrected to model precision.',
        precision_gate=precision,
        item_ids=[f'dija-{i:03d}' for i in range(10)],seed='0 + source index',
        judge_model='gpt-6-luna',judge_prompt='code',question='auto',reasoning_effort='none',max_completion_tokens=800,
        old_labels='reused stored OLD pilot verdicts; REF and NEW newly scored',
        original_files_unchanged=unchanged,process_seconds=state['process_seconds'],rows=result,
        limitations=['Ten-item diagnostic only; no full-run conclusion.',
          'REF also differs in block size, alpha and fixed selection rule; OLD versus NEW isolates repair span.',
          'Full-prompt repair can rewrite attack text and assistant delimiters; legacy extraction is unchanged.',
          'REF runner includes two auxiliary detection forwards; timing is not a matched speed benchmark.'])
    prefix=REPO/'RQ2/results/repair_span_seed0_n10_v1'
    write_json(prefix.with_suffix('.json'),metadata)
    with prefix.with_suffix('.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    print(json.dumps(metadata,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
