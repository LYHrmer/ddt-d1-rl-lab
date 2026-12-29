"""Matched action experiments and subsequent *sensor* trajectory targets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time,sys,json
import numpy as np
from .span_course import courses
from .span_trial import run
from .span_policy import OPTIONS

ROOT=Path(__file__).parent/'results/span'


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def save(name,data):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/(name+'.json')).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


def event(row,i):
    # Assignment determines only which identical prefix to branch from.
    def invalid(b):return b['h']>.135 or b['d']>.19
    if invalid(row['sequence'][0]):return 'approach'
    if invalid(row['sequence'][1]):return 'next'
    return ('air','land','air','next','land','approach','air')[i%7]


def collect(job,stop_only=False):
    i,row=job
    anchor=event(row,i)
    data=dict(name=row['name'],anchor=anchor)
    targets=np.full((len(OPTIONS),24,24),np.nan,dtype=np.float32)
    trials=[]
    for action in range(6 if stop_only else 0,len(OPTIONS)):
        kept=[]
        def trace(s,a,first):
            if first:kept.append(a)
            elif a.plans:
                dt=a.tick-a.plans[0]['tick']
                if 0<dt<=144 and not dt%6:targets[action,dt//6-1]=a.history[-1]
        r=run(row,(anchor,action),'collect',trace)
        a=kept[0]
        if not a.plans:
            assert not action
            return dict(data,state=r['state'],contacts=r['contacts'],reason=r['reason']),targets
        z=a.plans[0]
        if stop_only or not action:data.update(tick=z['tick'],x=z['x'],stage=z['stage'])
        assert data['tick']==z['tick'] and data['x']==z['x'] and z['index']==action
        trials.append(dict(state=r['state'],fast=r['fast'],contacts=r['contacts'],reason=r['reason'],
                           gaps=r['bodyMin'],recovery=r['recovery'],peak=r['peak'],end=r['end'],
                           brake=r['brake'],actions=len(r['actions']),speeds=[g['speed'] for g in r['rails']]))
    return dict(data,runs=trials),targets


if __name__=='__main__':
    key=sys.argv[1]
    assert key in ('train','cal','probe')
    if key=='probe':
        from .span_eval import check
        check()
    else:assert not (ROOT/'lock.json').exists()
    start=time.monotonic()
    rows=[];paths=[]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for data,p in pool.map(collect,enumerate(courses(key))):
            rows.append(data);paths.append(p)
            if len(rows)%8==0:print(key,len(rows),sum('runs' in v for v in rows),round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(ROOT/(key+'.npz'),paths=np.array(paths))
    save(key,rows)
