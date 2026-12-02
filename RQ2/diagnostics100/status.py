"""Read-only progress; safe to print, no responses, API keys, or judge reasoning."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[2]/'RQ2/outputs/diagnostics/hypotheses100_v1')
    root=p.parse_args().output_dir
    for name in ['pipeline_status.json','generation_status.json','judge_status.json']:
        file=root/name
        if not file.exists():continue
        data=json.loads(file.read_text())
        if data.get('pid'):
            try:os.kill(data['pid'],0);data['process_alive']=True
            except ProcessLookupError:data['process_alive']=False
        print(name,json.dumps(data,ensure_ascii=False))
    directory=root/'items'
    if directory.exists():
        files=sorted(directory.glob('dija-*.json'))
        if files:
            durations=[json.loads(f.read_text())['item_seconds'] for f in files]
            mean=sum(durations)/len(durations)
            print(f'DIJA: {len(files)}/100; mean {mean:.1f} sec/item; remaining DIJA generation ~{(100-len(files))*mean/3600:.2f} hours')
    print('Final scalar report: RQ2/results/hypotheses100_v1/report.json (created after all stages finish)')


if __name__=='__main__':main()
