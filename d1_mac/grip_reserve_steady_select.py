"""From-rest candidate selection with a low-complexity causal deployment guard."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_reserve_steady import Steady
from .grip_reserve_steady_train import archive
from .test_grip_joint import trial


def evaluate(job):
    i,case,w=job
    agent=Steady(steady_weights=np.asarray(w))
    r=trial(case,lambda:agent)
    return dict(row=i,features=agent.steady_context,candidate=r)


def score(r):
    if not r['passed']:return -55.
    return 3*r['active_steps']-35*r['speed_rmse_mps']-.028*r['upward_Ns']-.13*r['peak_pitch_deg']


def screen(pool,out,epochs):
    cases=archive()
    slow=[i for i,c in enumerate(cases) if c['command']<.60]
    hard=[i for i in slow if not cases[i]['current']['passed']]
    guards=[i for i in slow if i not in hard]
    guards.sort(key=lambda i:score(cases[i]['current']))
    spread=guards[16::21][:16]
    guards=guards[:16]+spread+[i for i in guards[16:] if i not in spread]
    assert len(set(guards))==len(slow)-8
    finalists=[]
    for e in epochs[-2:]:
        finalists+=e['rows'][:4]
    finalists.sort(key=lambda r:-r['score'])
    for i,f in enumerate(finalists):
        f['episodes']=[]
        f['rank']=i
    stages=[]
    for n,k in ((0,3),(32,1),(len(guards),1)):
        ids=hard+guards[:n]
        jobs=[]
        for f in finalists:
            done={r['row'] for r in f['episodes']}
            jobs.extend((f,i) for i in ids if i not in done)
        print('Screen',len(jobs),len(finalists),flush=True)
        results=pool.map(evaluate,[(i,cases[i],f['w']) for f,i in jobs])
        for count,((f,i),r) in enumerate(zip(jobs,results,strict=True)):
            f['episodes'].append(r)
            if count%60==59:
                print('Confirmed',count+1,flush=True)
        def quality(f):
            fixed=sum(r['candidate']['passed'] for r in f['episodes'] if r['row'] in hard)
            val=sum(score(r['candidate']) for r in f['episodes'])
            return fixed,val
        finalists.sort(key=quality,reverse=True)
        stage=[dict(rank=f['rank'],w=f['w'],fixed=quality(f)[0],value=quality(f)[1],n=len(ids)) for f in finalists]
        stages.append(stage)
        print('Top',[(q['rank'],q['fixed'],round(q['value'],2)) for q in stage],flush=True)
        if n<=32:(out/f'pair{n}.json').write_text(json.dumps(finalists))
        (out/'screen.json').write_text(json.dumps(stages))
        finalists=finalists[:k]
    top=finalists[0]
    rows=sorted(top['episodes'],key=lambda r:r['row'])
    if [r['row'] for r in rows]!=slow:raise ValueError('Missing steady scenario')
    (out/'candidates.json').write_text(json.dumps(rows))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('out',type=Path)
    args.add_argument('--workers',type=int,default=3)
    a=args.parse_args()
    epochs=json.loads((a.out/'epochs.json').read_text())
    assert len(epochs)==8
    with ProcessPoolExecutor(a.workers) as pool:
        screen(pool,a.out,epochs)


if __name__=='__main__':
    main()
