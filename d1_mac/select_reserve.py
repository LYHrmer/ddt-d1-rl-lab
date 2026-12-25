"""Re-rank reserve policies in full, independent simulations from rest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import time
import json
import numpy as np
from .reserve_cases import ROOT, archive, evaluate
from .grip_reserve import Reserve, VERSION

def score(job):
    c,w=job
    r=evaluate(c,partial(Reserve,action=np.asarray(w)))
    return [int(r['passed']),int(r['active_steps']),round(r['speed_rmse_mps'],5),
            round(r['upward_Ns'],3),round(r['peak_pitch_deg'],3)]

def rank(rows):
    return sum((40+4*a-48*e-.026*j-.19*p if ok else -44) for ok,a,e,j,p in rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args()
    cases=list(archive())
    hard=[i for i,c in enumerate(cases) if not c['previous']['passed']]
    guard=[i for i,c in enumerate(cases) if c['previous']['passed']]
    guard.sort(key=lambda i:-cases[i]['previous']['speed_rmse_mps'])
    test=hard[::4]+guard[::60]
    challenge=[i for i in hard if i not in test]+[i for i in guard[:64:2] if i not in test]
    screened=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for k in range(12):
            for _ in range(180):
                try:
                    base=json.loads((args.work/'epochs.json').read_text())
                    record=base['epochs'][k]['records']
                    break
                except (IndexError,json.JSONDecodeError,FileNotFoundError):
                    time.sleep(2)
            else:raise RuntimeError('Incomplete search')
            row=next((r for r in record if r['rollouts'][0][0] and r['rollouts'][0][2]==4),record[0])
            scores=list(pool.map(score,[(cases[i],row['action']) for i in test]))
            screened.append(dict(generation=k,action=row['action'],screen=scores,score=rank(scores)))
            print(k,scores[0],sum(r[0] for r in scores),round(rank(scores),1),flush=True)
            (args.work/'screen.json').write_text(json.dumps(screened))
        deployable=[r for r in screened if r['screen'][0][:2]==[1,4]]
        finalists=sorted(deployable,key=lambda x:-x['score'])[:4]
        if not finalists:raise RuntimeError('No policy passed #46 actively')
        for item in finalists:
            scores=list(pool.map(score,[(cases[i],item['action']) for i in challenge]))
            item.update(challenge=scores,total=rank(scores)+item['score'])
            print('final',item['generation'],len(scores),sum(r[0] for r in scores),round(item['total'],2),flush=True)
            (args.work/'screen.json').write_text(json.dumps(screened))
    chosen=max(finalists,key=lambda x:x['total'])
    args.out.mkdir(exist_ok=True,parents=True)
    data=dict(**base,screen=test,challenge=challenge,shortlist=screened)
    policy=dict(version=VERSION,generation=chosen['generation'],action=chosen['action'])
    for name,r in [('training',data),('policy',policy)]:
        (args.out/(name+'.json')).write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    print('selected',chosen['generation'],flush=True)
if __name__=='__main__':main()
