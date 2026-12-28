"""Second CEM pass from rest. Never infer safety from a copied contact state."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
from .grip_phase import LIMIT
from .phase_cases import ROOT
from .select_phase import trial,risks,score,save

SEED=915108


def run(job):
    i,c,w,t=job
    _,r=trial(job)
    return dict(reward=score(c['wheel'],r),passed=r['passed'],active=r['active_steps'],
                end=r['end_x_m'],pitch=r['peak_pitch_deg'],rmse=r['speed_rmse_mps'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    cases=json.loads((a.work/'wheel.json').read_text())
    gate=json.loads((ROOT/'risk.json').read_text())['gate']
    heads=risks(a.work,gate)
    urgent=[i for i in heads if cases[i]['default']['passed'] and not cases[i]['previous']['passed']
            and not cases[i]['wheel']['passed']]
    rng=np.random.default_rng(SEED)
    falls=[i for i in heads if cases[i]['wheel']['state']=='fallen' and i not in urgent]
    stalls=[i for i in heads if cases[i]['wheel']['state']=='stall']
    guards=[i for i in heads if cases[i]['wheel']['passed']]
    for ids in (falls,stalls,guards):rng.shuffle(ids)
    initial=json.loads((ROOT/'training.json').read_text())['epochs']
    seeds=np.array([e['records'][0]['action'] for e in initial])
    mean=seeds.mean(0)
    sd=.69*LIMIT
    record=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for n in range(8):
            ids=urgent+[falls[n],stalls[n],guards[n],guards[n+8]]
            x=np.clip(rng.normal(mean,sd,(10,len(mean))),-LIMIT,LIMIT)
            x[0]=mean
            x[1]=seeds[n]
            x[:,13]=abs(x[:,13])
            outcomes=iter(pool.map(run,[(i,cases[i],w,gate) for w in x for i in ids]))
            rows=[]
            for w in x:
                results=[next(outcomes) for i in ids]
                values=[r['reward']+14*r['end']-24*r['rmse']-.23*r['pitch'] for r in results]
                total=sum(values)+.5*values[0]+.22*min(values)
                rows.append(dict(score=total,action=w.tolist(),results=results))
            rows.sort(key=lambda r:-r['score'])
            elite=np.array([r['action'] for r in rows[:4]])
            mean=.23*mean+.77*elite.mean(0)
            sd=np.maximum(.11*LIMIT,.32*sd+.68*elite.std(0))
            record.append(dict(ids=ids,records=rows))
            save(ROOT/'refinement.json',dict(seed=SEED,gate=gate,epochs=record))
            print(n,[int(r['passed']) for r in rows[0]['results']],
                  sum(r['results'][0]['passed'] for r in rows),flush=True)
if __name__=='__main__':main()
