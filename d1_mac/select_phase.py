"""Screen contact control on historical risks, before opening the new validation set."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import time
import numpy as np
from .phase_cases import ROOT,measure
from .phase_prediction import features,forecast,risk_model
from .grip_phase import Phase,VERSION


def save(file,d):
    file.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')


def risks(work,threshold):
    heads={}
    w=risk_model()
    for i,s in enumerate(json.loads((work/'peaks.json').read_text())):
        if s<threshold-1.e-8:continue
        state=(0.,)*4
        for k,row in enumerate(np.load(work/f'wheel-{i}.npy')):
            x,state=features(row,state)
            p=forecast(x,w)
            if max(p)>=threshold:
                heads[i]=int(p[1]>p[0])
                break
    return heads


def trial(job):
    i,c,w,t=job
    m,a=measure(c,Phase,action=np.asarray(w),threshold=t)
    if not a.phase_steps:raise ValueError(('No activation',i,t))
    return i,m


def score(a,b):
    def reward(x):
        n=x['active_steps']
        return (6*n+11*(n==4)-150*x['speed_rmse_mps']-55*x['p95_mps']-.16*x['peak_pitch_deg']
                -.017*x['upward_Ns']-.015*(x['front_abs_ms']+x['rear_abs_ms']))
    if a['passed'] and not b['passed']:return -192.
    if b['passed'] and not a['passed']:return 105.+5*b['active_steps']+10*(b['active_steps']==4)
    return reward(b)-reward(a) if a['passed'] else 0.


def stats(ids,results,cases):
    ok=[cases[i]['wheel']['passed'] for i in ids]
    return dict(fixed=sum(not p and results[i]['passed'] for p,i in zip(ok,ids)),
                lost=sum(p and not results[i]['passed'] for p,i in zip(ok,ids)),
                reward=sum(score(cases[i]['wheel'],results[i]) for i in ids))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    lab=args.work
    cases=json.loads((lab/'wheel.json').read_text())
    t=json.loads((ROOT/'risk.json').read_text())['gate']
    heads=risks(lab,t)
    focus=[i for i in heads if not cases[i]['previous']['passed'] and cases[i]['default']['passed']]
    samples=[]
    for j in (0,1):
        for state in ('fallen','stall','finish'):
            ids=[i for i in heads if heads[i]==j and i not in focus and cases[i]['wheel']['state']==state]
            n=(7 if j==0 else 3) if state=='finish' else (6 if j==0 else 3)
            samples.extend(ids[k] for k in np.linspace(0,len(ids)-1,min(n,len(ids)),dtype=int))
    ids=focus+samples
    records=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for epoch in range(12):
            for _ in range(400):
                try:
                    w=json.loads((ROOT/'training.json').read_text())['epochs'][epoch]['records'][0]['action']
                    break
                except (IndexError,json.JSONDecodeError,FileNotFoundError):time.sleep(2)
            else:raise ValueError('Incomplete training file')
            results=dict(pool.map(trial,[(i,cases[i],w,t) for i in ids]))
            save(lab/f'screen-{epoch}.json',results)
            total=stats(ids,results,cases)
            part=[stats([i for i in ids if heads[i]==j],results,cases) for j in (0,1)]
            records.append(dict(epoch=epoch,action=w,part=part,**total))
            save(lab/'screen.json',dict(ids=ids,records=records))
            print(epoch,len(ids),total['fixed'],total['lost'],round(total['reward']),flush=True)

if __name__=='__main__':main()
