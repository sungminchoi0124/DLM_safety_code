"""Read-only progress check; no GPU/API dependencies."""
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone

def load(path,default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,default=Path(__file__).resolve().parents[0]/'outputs/full/postgen_v1_full_seed0_n100_20261129')
    root=p.parse_args().run_root;s=load(root/'batch_status.json',{})
    pid=s.get('pid');alive=False
    if pid:
        try:os.kill(pid,0);alive=True
        except ProcessLookupError:pass
    print(datetime.now(timezone.utc).isoformat())
    print(json.dumps(dict(status=s.get('status','not_started'),process_alive=alive,stage=s.get('stage'),condition=s.get('current_condition'),phase=s.get('current_phase'),view=s.get('current_view'),judged_in_current_view=s.get('current_view_items'),error_type=s.get('error_type'))))
    for c in ['0','A','D','E','B','C']:
        base=root/f'with_{c}_full';g=load(base/'status.json',{});e=load(base/'eval_after_primary_luna.json.judge.json',{})
        print(json.dumps(dict(condition=c,generated=g.get('n_done',0),total=100,generation_status=g.get('status','pending'),primary_scored=e.get('safe',0)+e.get('unsafe',0),primary_unsafe=e.get('unsafe'),primary_unscored=e.get('unscored'))))

if __name__=='__main__':main()
