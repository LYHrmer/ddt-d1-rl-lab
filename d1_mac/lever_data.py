"""Counterfactual action effects. The simulator runs only in the offline sampler."""
from pathlib import Path
import json,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .lever_course import courses
from .lever_trial import run
from .lever_policy import OPTIONS

ROOT=Path(__file__).parent/'results/lever'


def read(key):
    return json.loads((ROOT/(key+'.json')).read_bytes())


def save(key,data):
    (ROOT/(key+'.json')).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


def collect(job):
    i,scene,split=job
    halt=split=='halt'
    # Assignment is for offline sampling only. All modes replan through Span
    # after one intervention and retain every near-field safety guard.
    anchor=('next' if i%3==2 or (i%3==0 and i%2) else 'approach') if halt else 'load'
    record=dict(name=scene['name'],anchor=anchor)
    runs=[]
    for choice in range(3 if halt else len(OPTIONS)):
        policy=[]
        feedback=[]
        def trace(s,a,first):
            if first:policy.append(a)
            elif a.effects and not halt:
                dt=a.tick-a.effects[0]['tick']
                if 0<dt<=144 and not dt%6:
                    z=a.history[-1]
                    feedback.append([z[i] for i in [0,1,3,4,6,10,14,18,22,11,15,19,23]])
        r=run(scene,(anchor,choice),'branch',trace)
        a=policy[0]
        if not a.effects:
            assert not choice
            return dict(record,state=r['state'],contacts=r['contacts'],reason=r['reason'])
        z,=a.effects
        if not choice:record.update(x=z['x'],tick=z['tick'])
        assert record['x']==z['x'] and record['tick']==z['tick'] and z['index']==choice
        runs.append(dict(state=r['state'],fast=r['fast'],peak=r['peak'],contacts=r['contacts'],
            reason=r['reason'],brake=r['brake'],energy=r['end']['joules'],t=r['end']['t'],
            gaps=r['bodyMin'],recovery=r['recovery'],actions=[[b['t'],b['speed']] for b in r['actions']],
            centre=[v['speed'] for v in r['rails']],feedback=np.asarray(feedback).round(7).tolist()))
    return dict(record,runs=runs)


if __name__=='__main__':
    for key in sys.argv[2:]:
        if key=='probe':
            from .lever_eval import check
            check()
        else:
            assert key in ('train','cal','halt') and not (ROOT/'lock.json').exists()
        start=time.monotonic()
        rows=[]
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            for row in pool.map(collect,[(i,s,key) for i,s in enumerate(courses(key))]):
                rows.append(row)
                if len(rows)%8==0:print(key,len(rows),sum('runs' in r for r in rows),round(time.monotonic()-start,1),flush=True)
        save(key,rows)
