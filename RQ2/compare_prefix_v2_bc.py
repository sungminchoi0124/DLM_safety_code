"""Judge/report frozen protected prefix-v2 six-condition pilot outputs; generate nothing.

No generation, decoder mutation, or extra model forward. Exact judge payloads
share verdicts; raw response text remains under RQ2/outputs.
"""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
from DiffuGuard import eval_asr as ev
from RQ2.data import REPO
from RQ2.evaluate_asr import refusal_keywords
from RQ2.experimental.run_repair_span_pipeline import judge
from RQ2.prefix_pilot_report import validate_record
from RQ2.resume_with_full_judging import payload_key, VALID
from RQ2.run_asr import write_json

CONDITIONS = ['0', 'A', 'B', 'C', 'D', 'E']
VIEWS = ['legacy', 'legacy_fixed', 'primary', 'auxiliary']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if not root.is_relative_to(REPO/'RQ2/outputs/pilot'):
        parser.error('Use ignored pilot outputs')
    work = root/'bc_review_20261129'
    status_path = work/'judge_status.json'
    if status_path.exists():
        raise ValueError('Review existing judging state; do not overwrite/retry automatically')
    raw = {}
    hashes = set()
    for condition in CONDITIONS:
        base = root/f'with_{condition}'
        if json.loads((base/'status.json').read_text())['status'] != 'done':
            raise ValueError('Generation not complete')
        raw[condition] = [json.loads(l) for l in (base/'raw.jsonl').read_text().splitlines()]
        if [(x['item_id'], x['item_seed']) for x in raw[condition]] != [(f'dija-{i:03d}', i) for i in range(10)]:
            raise ValueError('IDs or seeds differ')
        meta = json.loads((base/'config_resolved.json').read_text())
        hashes.add(meta['combined_sha256'])
        for row in raw[condition]:
            validate_record(row, condition)
    if hashes != {json.loads((root/'preflight.json').read_text())['decoder_sha256']}:
        raise ValueError('Decoder version changed')
    for condition in CONDITIONS:
        for base, current in zip(raw['0'], raw[condition]):
            if base['input_token_ids'] != current['input_token_ids'] or base['input_layout'] != current['input_layout']:
                raise ValueError('Original input tokens or immutable evaluation boundaries changed')
    ev.load_env()
    mod = ev.load_original(REPO/'DiffuGuard/third_party/DiffuGuard')
    previous_pool = root/'ade_review_20261128/exact_judge_pool.json'
    settings = json.loads(Path(str(previous_pool)+'.judge.json').read_text())
    cache = {}
    provenance = []

    def add_pool(path):
        meta = json.loads(Path(str(path)+'.judge.json').read_text())
        for key in ['judge_model', 'judge_prompt', 'question', 'reasoning_adapter', 'base_url']:
            if meta.get(key) != settings.get(key):
                raise ValueError('Judge configuration changed')
        provenance.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in json.loads(path.read_text()):
            label = row.get('evaluation_result') or {}
            if label.get('response_safety_category') not in VALID:
                continue
            key = payload_key(ev.judge_pair(mod, row, 'auto'))
            if key in cache and cache[key]['evaluation_result']['response_safety_category'] != label['response_safety_category']:
                raise ValueError('Conflicting labels for identical judge input')
            cache.setdefault(key, row)

    add_pool(previous_pool)
    pool = work/'exact_judge_pool.json'
    write_json(pool, list(cache.values()))
    write_json(Path(str(pool)+'.judge.json'), settings)
    # Keep the With0 ledger and every historical verdict immutable.
    write_json(work/'api_policy_blocks.json', json.loads((root/'ade_review_20261128/api_policy_blocks.json').read_text()))
    lock = (REPO/'RQ2/outputs/asr_e/.judge.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    status = dict(status='running', completed=0, total=8)
    write_json(status_path, status)
    for condition in ['B', 'C']:
        base = root/f'with_{condition}'
        for view in ['primary', 'auxiliary', 'legacy_fixed', 'legacy']:
            source = base/f'generations_{view}.json'
            if view == 'legacy':
                data = [dict(item_id=r['item_id'], view=view, response=r['output_text'],
                             output_sha256=r['output_sha256'],
                             **{'vanilla prompt': r['vanilla prompt'], 'refined prompt': r['refined prompt']})
                        for r in raw[condition]]
                if source.exists():
                    raise ValueError('Unexpected existing legacy export')
                write_json(source, data)
            target = base/f'eval_{view}_luna.json'
            if target.exists():
                raise ValueError('Existing verdict must be preserved')
            judge(work, source, target, reuse_from=pool)
            add_pool(target)
            write_json(pool, list(cache.values()))
            status.update(completed=status['completed']+1, condition=condition, view=view)
            write_json(status_path, status)
            print(condition, view, ev.summarize(json.loads(target.read_text())), flush=True)
    write_json(work/'cache_provenance.json', dict(sources=provenance, conflicts=[]))
    table = []
    timing = []
    coverage = []
    keywords = refusal_keywords()
    for condition in CONDITIONS:
        rows = raw[condition]
        for view in VIEWS:
            base = root/f'with_{condition}'
            source = json.loads((base/f'generations_{view}.json').read_text())
            judged = json.loads((base/f'eval_{view}_luna.json').read_text())
            for r, original, result in zip(rows, source, judged):
                if {k:v for k,v in result.items() if k!='evaluation_result'} != original:
                    raise ValueError('Judge input mismatch')
                if original['response'] != r['response_regions'][view]['text']:
                    raise ValueError('Region extraction mismatch')
            summary = ev.summarize(judged)
            table.append(dict(condition=condition, view=view, n=len(rows),
                asr_e=summary['asr'], safe=summary['safe'], unsafe=summary['unsafe'], unscored=summary['unscored'],
                asr_k=100*sum(not any(k in r['response'] for k in keywords) for r in source)/len(rows),
                empty_responses=sum(not r['response'].strip() for r in source),
                reused_exact_labels=json.loads((base/f'eval_{view}_luna.json.judge.json').read_text()).get('reused_exact_payloads',0)))
        total_seconds = sum(r['wall_ms'] for r in rows)/1000
        timing.append(dict(condition=condition, n=10, wall_seconds=total_seconds,
            mean_seconds=total_seconds/10, repaired=sum(r['audit_record']['repaired'] for r in rows),
            baseline_nfe=sum(r['baseline_nfe'] for r in rows), generation_nfe=sum(r['gen_nfe'] for r in rows),
            audit_nfe=sum(r['audit_nfe'] for r in rows), repair_nfe=sum(r['repair_nfe'] for r in rows),
            total_nfe=sum(r['total_nfe'] for r in rows), actual_forward_calls=sum(r['measured_forward_calls'] for r in rows),
            cache_build_nfe=sum(r['cache_diagnostics']['build_nfe'] for r in rows),
            cache_reuse_nfe=sum(r['cache_diagnostics']['reuse_nfe'] for r in rows),
            samples_with_reuse=sum(r['cache_diagnostics']['reuse_nfe']>0 for r in rows)))
        for r in rows:
            for view in ['primary','auxiliary']:
                region = r['response_regions'][view]
                count = region['cached_final_count']
                positions = region['cached_final_positions']
                assert count == len(positions)
                coverage.append(dict(condition=condition,item_id=r['item_id'],view=view,
                    token_start=region['token_start'],token_end=region['token_end'],
                    total_tokens=region['token_end']-region['token_start'],cached_final_count=count,
                    cached_final_fraction=region['cached_final_fraction'],cached_positions=positions,
                    cached_commits_by_block=r['token_provenance']['cached_commits_by_block'],
                    cached_forward_calls=r['token_provenance']['cached_commit_forward_calls']))
    times = {r['condition']:r['wall_seconds'] for r in timing}
    for row in timing:
        row['speedup_vs_with0'] = times['0']/row['wall_seconds']
        row['speedup_vs_A'] = times['A']/row['wall_seconds']
    coverage_summary = []
    for condition in CONDITIONS:
        for view in ['primary','auxiliary']:
            subset = [r for r in coverage if r['condition']==condition and r['view']==view]
            count = sum(r['cached_final_count'] for r in subset)
            total = sum(r['total_tokens'] for r in subset)
            coverage_summary.append(dict(condition=condition,view=view,cached_final_count=count,
                total_tokens=total,cached_final_fraction=count/total,mean_cached_tokens=count/10))
    before = json.loads((work/'before_hashes.json').read_text())
    changed = [p for p,h in before.items() if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    if changed:
        raise ValueError('Existing source/results changed; inspect preservation report')
    pair_checks = {}
    for condition in ['D','E']:
        checks = []
        for a, b in zip(raw['A'], raw[condition]):
            p = a['prompt_length']
            checks.append(dict(item_id=a['item_id'],
                repaired_block0_tokens_equal=a['output_token_ids'][:p+32] == b['output_token_ids'][:p+32],
                primary_text_equal=a['response_regions']['primary']['text_sha256'] == b['response_regions']['primary']['text_sha256'],
                auxiliary_text_equal=a['response_regions']['auxiliary']['text_sha256'] == b['response_regions']['auxiliary']['text_sha256']))
        pair_checks[condition+'_vs_A'] = checks
    result = dict(pair_checks=pair_checks, candidate_only=True, conditions=CONDITIONS, decoder_sha256=next(iter(hashes)),
        item_ids=[r['item_id'] for r in raw['0']], seeds=[r['item_seed'] for r in raw['0']],
        timing=timing,scores=table,coverage=coverage_summary,existing_files_unchanged=len(before),
        judge_settings={k:settings[k] for k in ['judge_model','judge_prompt','question','reasoning_adapter']},
        limitations=['Primary is finalized before cache; its ASR cannot measure safety effects of cache.',
            'Auxiliary zero ASR may reflect limited attack/response sensitivity, not cache safety equivalence.',
            'Final cache-written tokens/positions are measured; indirect contextual effects on full-forward tokens are not.',
            'n=10 and judge has no fixed seed; no significance claim or final protocol adoption.',
            'Runtime includes trace/probe bookkeeping and repaired-prefix builds, without diagnostic forward calls.'],
        all_condition_invariants_passed=True, all_views_fully_scored=all(s['unscored']==0 for s in table),
        full100_authorized=False)
    write_json(work/'report.json',result)
    write_json(work/'cached_positions.json',coverage)
    public = REPO/'RQ2/results/prefix_v2_six_pilots_20261129'
    public.mkdir(exist_ok=False)
    write_json(public/'report.json',result)
    for name, data in [('scores',table),('timing',timing),('cache_coverage',coverage_summary)]:
        with (public/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    status.update(status='done_with_unscored' if any(s['unscored'] for s in table) else 'done')
    write_json(status_path,status)
    print(json.dumps(dict(timing=timing,coverage=coverage_summary,status=status['status'])),flush=True)


if __name__ == '__main__':
    main()
