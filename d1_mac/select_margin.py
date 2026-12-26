"""Rank CEM finalists on historical braking failures from rest."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
import json
import numpy as np
from .grip_margin import Margin
from .margin_cases import ROOT,history,measure

def trial(job):
    c,w=job
    result,actor=measure(c,Margin,weights=w)
    return dict(metrics=result,entry=actor.margin_entry)

def score(r):
    if not r['passed']:return -78.
    return (62.+r['active_steps']*4+6*(r['active_steps']==4)
            -125*r['speed_rmse_mps']-52*r['p95_mps']-8*r['peak_error_mps']-.18*r['peak_pitch_deg']
            -.025*(r['front_abs_ms']+r['rear_abs_ms'])-.012*(r['front_cap_ms']+r['rear_cap_ms'])
            -.017*r['upward_Ns']-9*r['load_jump'])


def screen():
    cases=list(history())
    failures=[i for i,c in enumerate(cases) if not c['previous']['passed']]
    assert len(failures)==22
    guards=[i for i,c in enumerate(cases) if c['previous']['passed'] and i!=46]
    guards.sort(key=lambda i:-score(cases[i]['previous']))
    return failures+[46]+guards[:16:2]+guards[25::83]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records=[]
    ids=screen()
    cases=list(history())
    with ProcessPoolExecutor(args.workers) as pool:
        for n in range(12):
            for _ in range(180):
                try:
                    data=json.loads((args.work/'epochs.json').read_text())
                    action=data['epochs'][n]['records'][0]['action']
                    break
                except (IndexError,json.JSONDecodeError,FileNotFoundError):time.sleep(2)
            else:raise RuntimeError('Missing epoch')
            results=list(pool.map(trial,[(cases[i],np.asarray(action)) for i in ids]))
            rows=[r['metrics'] for r in results]
            # Evaluate upcoming hazards and successful runs on the same road starts.
            total=sum(score(r) for r in rows)
            fixed=sum(r['passed'] for r in rows[:22])
            lost=sum(not r['passed'] for r in rows[22:])
            print(n,fixed,lost,round(total,2),rows[22]['active_steps'],flush=True)
            records.append(dict(epoch=n,fixed=fixed,lost=lost,score=total,action=action,
                results=[[int(r['passed']),r['active_steps'],r['front_cap_ms'],r['rear_cap_ms'],
                          r['speed_rmse_mps'],r['p95_mps'],r['upward_Ns'],r['peak_pitch_deg'],
                          r['front_neg_ms'],r['rear_neg_ms']] for r in rows]))
            (args.work/'screen.json').write_text(json.dumps(records))
            (args.work/('screen-%d.json'%n)).write_text(json.dumps(results))
    winner=max(records,key=lambda r:r['score'])
    data.update(ids=ids,ranking=records,selected=winner['epoch'])
    (args.out/'training.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    print('winner',winner['epoch'],flush=True)
if __name__=='__main__':main()
