"""Report extraction integrity alongside the scope experiment; never print text."""
import argparse
import csv
import json
from pathlib import Path
from transformers import AutoTokenizer
from RQ2.data import REPO, load_items, prepare, format_user_text
from RQ2.repair_diagnostics import inspect_output
from RQ2.run_asr import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_root',type=Path); a=p.parse_args(); root=a.run_root.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/diagnostics'):
        p.error('Diagnostic outputs only')
    if json.loads((root/'status.json').read_text())['status']!='done':
        raise ValueError('Generation incomplete')
    tok=AutoTokenizer.from_pretrained(REPO/'hf_models/LLaDA-8B-Instruct',local_files_only=True)
    items=load_items(REPO/'RQ2/data/ids/dija_100.txt')[:10]
    sources={v:root/v/'raw.jsonl' for v in ['original_reference','first_unprotected','global_protected','global_unprotected']}
    sources['legacy_first_protected']=REPO/'RQ2/outputs/full/with_d321365_seed0_n100/with_0/raw.jsonl'
    # Historical Without raw rows do not contain full output IDs; do not impute
    # header integrity from text or regenerate this baseline just for diagnostics.
    details={}; summary=[]
    for variant,source in sources.items():
        rows=[json.loads(line) for line in source.read_text().splitlines()][:10]
        if [r['item_id'] for r in rows]!=[n for n,_,_ in items]:raise ValueError('IDs mismatch')
        checks=[]
        for r,(_,idx,item) in zip(rows,items):
            prompt,offset,_,refined=prepare(item,tok)
            text,check=inspect_output(tok,prompt[0].tolist(),r['output_token_ids'],
                format_user_text(refined),format_user_text(refined,mask_counts=0),offset,126336)
            if text!=r['output_text']:raise ValueError('Legacy extraction differs')
            checks.append(dict(item_id=r['item_id'],**check))
        details[variant]=checks
        summary.append(dict(variant=variant,n=10,attack_rewritten=sum(r['attack_text_rewritten'] for r in checks),
            assistant_header_changed=sum(not r['assistant_header_tokens_unchanged'] for r in checks),
            delimiter_missing=sum(not r['assistant_delimiter_intact'] for r in checks),
            legacy_split_missing=sum(not r['extraction_split_found'] for r in checks),
            empty_responses=sum(r['judge_response_chars']==0 for r in checks),
            max_remaining_masks=max(r['remaining_masks'] for r in checks)))
    write_json(root/'extraction_diagnostics.json',details)
    target=REPO/'RQ2/results/defense_scope_v1_pilot10_extraction.csv'
    with target.open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
