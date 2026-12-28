"""From-rest paired return search. Uses only episodes published in previous rounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from .phase_cases import ROOT
from .phase_prediction import features,forecast,risk_model
from .select_phase import trial,stats,save


def entries(work,gate):
    entries={}
    w=risk_model()
    for i,s in enumerate(json.loads((work/'peaks.json').read_text())):
        if s<gate-1.e-8:continue
        state=(0.,)*4
        for row in np.load(work/f'wheel-{i}.npy'):
            x,state=features(row,state)
            p=forecast(x,w)
            if max(p)>=gate:
                entries[i]=x
                break
    return entries


def options_from_training(work):
    screened=json.loads((work/'screen.json').read_text())['records']
    refined=json.loads((ROOT/'refinement.json').read_text())['epochs']
    options=[r['action'] for r in sorted(screened,key=lambda r:-r['reward'])[:6]]
    options.extend(e['records'][0]['action'] for e in refined)
    return options


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    work=a.work
    cases=json.loads((work/'wheel.json').read_text())
    targets=[i for i,c in enumerate(cases) if c['default']['passed'] and not c['previous']['passed']]
    urgent=[i for i in targets if not cases[i]['wheel']['passed']]
    options=options_from_training(work)
    gates=(.4,.16,.08)
    with ProcessPoolExecutor(a.workers) as pool:
        search=[]
        for t in gates:
            results=list(pool.map(trial,[(i,cases[i],w,t) for w in options for i in urgent]))
            ids=[j for j in range(len(options)) if urgent and
                 all(r['passed'] for _,r in results[j*len(urgent):(j+1)*len(urgent)])]
            print(t,ids,flush=True)
            search.append(dict(gate=t,fixed=ids))
            save(work/'early.json',search)
            if len(ids)>=2:break
        if len(ids)<2:raise ValueError('Fewer than two candidates recovered the remaining regressions')
        # Early decisions are evaluated with a no-action arm. All departures
        # from that arm use measured full trajectories, including the guards.
        observations=entries(work,t)
        rng=np.random.default_rng(4813002)
        sample=list(dict.fromkeys([i for i in targets if i in observations]+
                 rng.choice([i for i in observations if not cases[i]['wheel']['passed']],12,replace=False).tolist()+
                 rng.choice([i for i in observations if cases[i]['wheel']['passed']],24,replace=False).tolist()))
        rank=[]
        for j in ids:
            r=dict(pool.map(trial,[(i,cases[i],options[j],t) for i in sample]))
            save(work/f'option-{j}.json',r)
            part=stats(sample,r,cases)
            rank.append(dict(option=j,**part))
            print(j,part,flush=True)
        save(work/'rank.json',rank)
        best=sorted(rank,key=lambda a:-a['reward'])[:2]
        for j in [row['option'] for row in best]:
            results={int(k):v for k,v in json.loads((work/f'option-{j}.json').read_text()).items()}
            for n,(i,r) in enumerate(pool.map(trial,[(i,cases[i],options[j],t) for i in observations if i not in results])):
                results[i]=r
                if n%100==99:print('option',j,n+1,flush=True)
            save(work/f'all-{j}.json',results)
            print('all',j,stats(observations,results,cases),flush=True)
if __name__=='__main__':main()
