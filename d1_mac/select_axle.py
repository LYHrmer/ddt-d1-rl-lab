"""Rank CEM finalists on historical braking failures from rest."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
import json
import numpy as np
from .grip_axle import Axle,VERSION,FEATURES
from .axle_cases import ROOT,history,measure

def trial(job):
    c,w=job
    result,actor=measure(c,Axle,weights=w)
    return dict(metrics=result,entry=actor.axle_entry)

def score(r):
    if not r['passed']:return -64.
    return (40.+r['active_steps']*3+3*(r['active_steps']==4)
            -55*r['speed_rmse_mps']-15*r['p95_mps']-.13*r['peak_pitch_deg']
            -.035*r['front_cap_ms']-.02*r['rear_cap_ms']-.006*(r['front_near_ms']+r['rear_near_ms'])
            -.022*r['upward_Ns']-17*r['load_jump'])

def screen():
    cases=list(history())
    failures=[i for i,c in enumerate(cases) if not c['previous']['passed']]
    assert len(failures)==26
    guards=[i for i,c in enumerate(cases) if c['previous']['passed'] and i!=46]
    guards.sort(key=lambda i:-(cases[i]['previous']['wheel_cap_ms']+cases[i]['previous']['speed_rmse_mps']))
    return failures+[46]+guards[:12:2]+guards[22::90]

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
            fixed=sum(r['passed'] for r in rows[:26])
            lost=sum(not r['passed'] for r in rows[26:])
            print(n,fixed,lost,round(total,2),rows[26]['active_steps'],flush=True)
            records.append(dict(epoch=n,fixed=fixed,lost=lost,score=total,action=action,
                results=[[int(r['passed']),r['active_steps'],r['front_cap_ms'],r['rear_cap_ms'],
                          r['speed_rmse_mps'],r['p95_mps'],r['upward_Ns'],r['peak_pitch_deg']] for r in rows]))
            (args.work/'screen.json').write_text(json.dumps(records))
            (args.work/('screen-%d.json'%n)).write_text(json.dumps(results))
    winner=max(records,key=lambda r:r['score'])
    data.update(ids=ids,ranking=records,selected=winner['epoch'])
    (args.out/'training.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    print('winner',winner['epoch'],flush=True)
if __name__=='__main__':main()
