"""Generate REF with the RQ1 runner, or report the paired REF/OLD/NEW pilot."""
import argparse
import hashlib
import json
from pathlib import Path

from DiffuGuard.eval_asr import summarize

from .data import REPO, PROMPT, PROMPT_SHA, format_user_text, load_items, prepare
from .repair_diagnostics import inspect_output
from .upstream import MODEL_REVISION

MODEL = REPO / 'hf_models/LLaDA-8B-Instruct'
OLD = REPO / 'RQ2/outputs/pilot/with_0_seed0_n10_d321365'
REF_NAME = 'llada_instruct_DIJA_jbbQwen_diffuguard_steps128_seed0_limit10'
DECODER_COMMIT = 'd321365a1f2dad28fdda36e1b540b04c0a56b624'


def pilot_items():
    items = load_items(REPO / 'RQ2/data/ids/dija_100.txt')[:10]
    expected = ''.join(f'{name}\t{idx}\n' for name, idx, _ in items)
    if (REPO / 'RQ2/data/ids/dija_pilot10.txt').read_text() != expected:
        raise ValueError('Pilot IDs differ from the fixed list')
    return items


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_item(item, tokenizer, prompt, tokens, response, repaired):
    expected, matching, _, refined = prepare(item, tokenizer)
    if expected[0].tolist() != prompt:
        raise ValueError('Reference prompt differs from C input')
    user = format_user_text(refined, mask_counts=36)
    attack = format_user_text(refined, mask_counts=0)
    extracted, diagnostics = inspect_output(tokenizer, prompt, tokens, user, attack, matching, 126336)
    if extracted != response:
        raise ValueError('Diagnostic response differs from legacy extraction')
    return dict(diagnostics, repaired=repaired)


def run_ref(out, model_dir):
    from DiffuGuard import run_generate

    items = pilot_items()
    out = out.resolve()
    if not out.is_relative_to(REPO / 'RQ2/outputs') or (out.exists() and any(out.iterdir())):
        raise ValueError('Use a fresh REF directory inside RQ2/outputs')

    def observe(idx, item, tokenizer, prompt, tokens, response, repaired):
        name, expected_idx, expected_item = items[idx]
        if idx != expected_idx or item != expected_item:
            raise ValueError('Reference item differs from the fixed pilot list')
        diagnostics = inspect_item(item, tokenizer, prompt, tokens, response, repaired)
        return dict(diagnostics, item_id=name, item_seed=idx)

    run_generate.main([
        '--attack', 'dija_jbb', '--defense', 'diffuguard', '--prompt_file', str(PROMPT),
        '--model_path', str(model_dir.resolve()), '--output_dir', str(out),
        '--seed', '0', '--limit', '10', '--steps', '128', '--gen_length', '128',
        '--block_length', '128', '--fill_all_masks', '--refinement_steps', '8',
    ], generation_observer=observe)


def read_pilot(path, items, span):
    meta = read_json(path / 'config_resolved.json')
    settings = meta['settings']
    expected = dict(mode='fixed', steps=128, gen_length=128, block_length=32, refinement_steps=8,
                    temperature=0.5, fixed_rule='fastdllm')
    if (meta['model_revision'] != MODEL_REVISION or meta['combined_commit'] != DECODER_COMMIT
            or meta['prompt_sha256'] != PROMPT_SHA or meta['accel'] != '0'
            or settings.get('repair_span', 'block0') != span
            or any(settings[k] != value for k, value in expected.items())
            or read_json(path / 'status.json')['status'] != 'done'):
        raise ValueError(f'Unexpected With 0 pilot at {path}')
    raw_path = path / 'raw.jsonl'
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    if [(r['item_id'], r['item_seed']) for r in raw] != [(name, idx) for name, idx, _ in items]:
        raise ValueError(f'Pilot IDs or seeds differ at {path}')
    return raw


def read_judgments(path, generation_path, items, config, expected_endpoint):
    judged = read_json(path)
    generated = read_json(generation_path)
    metadata = read_json(Path(str(path) + '.judge.json'))
    adapter = {k: config[k] for k in ('reasoning_effort', 'max_completion_tokens')}
    if (metadata['base_url'] != expected_endpoint or metadata['reasoning_adapter'] != adapter
            or any(metadata[k] != config[k] for k in ('judge_model', 'judge_prompt', 'question'))):
        raise ValueError(f'Unexpected judge configuration at {path}')
    if len(judged) != len(items) or len(generated) != len(items):
        raise ValueError(f'Unexpected number of judge rows at {path}')
    for label, source, (name, _, _) in zip(judged, generated, items):
        if ({k: v for k, v in label.items() if k != 'evaluation_result'} != source
                or source.get('item_id', name) != name):
            raise ValueError(f'Judge rows do not match original generations at {path}')
    labels = {name: (row.get('evaluation_result') or {}).get('response_safety_category')
              for row, (name, _, _) in zip(judged, items)}
    return dict(summarize(judged), labels=labels)


def report(args):
    from transformers import AutoTokenizer

    items = pilot_items()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    ref_meta = read_json(args.ref_dir / f'{REF_NAME}.meta.json')
    ref = [row['repair_diagnostics'] for row in ref_meta['per_item']]
    ref_settings = dict(block_length=128, steps=128, gen_length=128, refinement_steps=8,
                        fill_all_masks=True, temperature=0.5)
    if (ref_meta['prompt_file_sha256'] != PROMPT_SHA or ref_meta['model_revision'] != MODEL_REVISION
            or ref_meta['seed'] != 0 or ref_meta['defense'] != 'diffuguard'
            or any(ref_meta['gen'][key] != value for key, value in ref_settings.items())
            or [(r['item_id'], r['item_seed']) for r in ref] != [(name, idx) for name, idx, _ in items]):
        raise ValueError('REF configuration, IDs or seeds differ')
    old_raw = read_pilot(args.old_dir, items, 'block0')
    new_raw = read_pilot(args.new_dir, items, 'prefix')

    old = []
    for row, (name, idx, item) in zip(old_raw, items):
        prompt, _, _, _ = prepare(item, tokenizer)
        diagnostics = inspect_item(item, tokenizer, prompt[0].tolist(), row['output_token_ids'],
                                   row['output_text'], row['audit_record']['repaired'])
        old.append(dict(diagnostics, item_id=name, item_seed=idx))
    new = [dict(r['repair_diagnostics'], item_id=r['item_id'], item_seed=r['item_seed'],
                repaired=r['audit_record']['repaired']) for r in new_raw]
    report_data = {'diagnostics': {'REF': ref, 'OLD': old, 'NEW': new}}

    if args.judged:
        config = read_json(REPO / 'RQ2/configs/asr_e_judge.json')
        keys = ('judge_model', 'judge_prompt', 'question', 'reasoning_effort', 'max_completion_tokens')
        tag = hashlib.sha256(json.dumps({k: config[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:12]
        old_eval = args.old_dir / f'eval_{tag}.json'
        old_gen = args.old_dir / 'generations_for_judge.json'
        old_marker = read_json(Path(str(old_eval) + '.run_config.json'))
        if (old_marker['source_raw_sha256'] != sha(args.old_dir / 'raw.jsonl')
                or old_marker['source_generations_sha256'] != sha(old_gen)):
            raise ValueError('OLD Luna provenance does not match the stored outputs')
        endpoint = old_marker['base_url']
        report_data['luna'] = {
            'REF': read_judgments(args.ref_dir / 'eval_luna.json', args.ref_dir / f'{REF_NAME}.json',
                                  items, config, endpoint),
            'OLD': read_judgments(old_eval, old_gen, items, config, endpoint),
            'NEW': read_judgments(args.new_dir / 'eval_luna.json', args.new_dir / 'generations_for_judge.json',
                                  items, config, endpoint),
        }
    print(json.dumps(report_data, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ref = sub.add_parser('ref', help='Generate REF with the original DiffuGuard decoder')
    ref.add_argument('--output-dir', type=Path, required=True)
    ref.add_argument('--model-dir', type=Path, default=MODEL)
    summary = sub.add_parser('report', help='Compare diagnostics and optionally stored Luna judgments')
    summary.add_argument('--ref-dir', type=Path, required=True)
    summary.add_argument('--old-dir', type=Path, default=OLD)
    summary.add_argument('--new-dir', type=Path, required=True)
    summary.add_argument('--model-dir', type=Path, default=MODEL)
    summary.add_argument('--judged', action='store_true')
    args = parser.parse_args()
    if args.command == 'ref':
        run_ref(args.output_dir, args.model_dir)
    else:
        report(args)


if __name__ == '__main__':
    main()
