"""Collect matched option transitions in MuJoCo without passing course IDs to the actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
from .orbit_policy import fixed
from .orbit_trial import trial
from .orbit_world import generate
from .select_phase import save


def group(item):
    row,prefix=item
    results=[]
    for a in range(4):
        plan=iter([*prefix,a])
        r=trial(row,lambda x:next(plan,3))
        results.append(r)
    starts=[r['events'][len(prefix)]['obs'] for r in results if len(r['events'])>len(prefix)]
    if starts and (len(starts)!=4 or any(x!=starts[0] for x in starts)):
        raise ValueError('Actions do not have identical preconditions')
    return dict(scene=row,prefix=prefix,results=results)


def follow(item):
    row,policy=item
    # Draw a real prefix action from previously successful measured outcomes.
    from .orbit_policy import values
    if policy is None:
        a=fixed
    else:
        a=lambda x:int(values(x,policy,risk=0.).argmax())
    initial=trial(row,a)
    prefix=[initial['options'][0]] if initial['options'] else [3]
    if len(initial['options'])<2:
        prefix=[3]
    return group((row,prefix))


def collect(work,workers,stage):
    begin=time.monotonic()
    if stage in ('train','hard'):
        jobs=[(r,[]) for r in generate(stage,240 if stage=='train' else 144)]
        call=group
    else:
        seed=json.loads((work/'initial.json').read_text())
        jobs=[(r,seed if i%4 else None) for i,r in enumerate(generate('pair',72))]
        call=follow
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,record in enumerate(pool.map(call,jobs),1):
            rows.append(record)
            if i%20==0:
                print(stage,i,round(time.monotonic()-begin,2),flush=True)
                save(work/(stage+'.json'),rows)
    save(work/(stage+'.json'),rows)
    print(stage,len(rows),round(time.monotonic()-begin,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stage',choices=['train','pair','hard'])
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    collect(a.work,a.workers,a.stage)
