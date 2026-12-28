"""Paired full physics trials. Only the scoring observer reads contact labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
import numpy as np
from .sense_cases import cases,read_base,save,validate
from .sense_estimator import metrics
from .grip_sense import Sense,KEYS,ROOT,signatures
from .chain_eval import Meter,evaluate as drive
from .blend_eval import report


class Audit(Meter):
    def __init__(self):
        super().__init__()
        self.truth=[]
        self.loads=[]
        self.actions=Counter()

    def decision(self,truth,est,mode):
        self.truth.append(truth)
        self.loads.append(est)
        self.actions[mode]+=1


def evaluate(row,untuned=False):
    meter=Audit()

    class Sensor(Sense):
        def __init__(self,disable=None):
            super().__init__(params=[0.]*len(KEYS) if untuned else None,disable=disable)

    r=drive(row,actor=Sensor,details=lambda g:(*g.delta_action,g.traction_std),meter=meter)
    if not meter.loads:
        raise ValueError('No sensor observations')
    y,z=np.asarray(meter.truth),np.asarray(meter.loads)
    return dict(r,options=dict(meter.actions),force_error=metrics(y,z)),y,z


def groups(rows):
    def engagement(subset):
        a=Counter()
        for r in subset:
            a.update(r['options'])
        return dict(a)
    return {g:report([r for r in rows if g=='all' or r['group']==g],gate_summary=engagement)
            for g in ('all','fresh','moving')}


def check_splits():
    seen=set()
    for stage in ('hard','near','train','calibration','validation','blind','confirm'):
        for c in cases(stage):
            key=tuple(sorted(c['domain'].items()))
            if key in seen:
                raise ValueError('Overlapping dynamics '+c['name'])
            seen.add(key)
    return len(seen)


def read(stage):
    d=json.loads((ROOT/(stage+'.json')).read_text())
    if d['weights']!=signatures():
        raise ValueError('Stale trial results')
    validate(d['rows'],stage)
    return d['rows']


def run(work,stages,workers):
    sig=signatures()
    print('Distinct domains',check_splits(),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for stage in stages:
            rows=[]
            truth=[]
            est=[]
            split='blind' if stage=='untuned' else stage
            fn=partial(evaluate,untuned=stage=='untuned')
            for r,y,z in pool.map(fn,read_base(work,split)):
                rows.append(r)
                truth.append(y)
                est.append(z)
                if len(rows)%32==0 or len(rows)<=2:
                    print(stage,len(rows),r['name'],r['current']['state'],flush=True)
            validate(rows,split)
            y,z=np.concatenate(truth),np.concatenate(est)
            data=dict(weights=sig,rows=rows,groups=groups(rows),estimator=metrics(y,z))
            if sig!=signatures():
                raise ValueError('Changed policy')
            save(ROOT/(stage+'.json'),data)
            for k,g in data['groups'].items():
                print(stage,k,[(g[a]['passed'],g[a]['active4']) for a in ('previous','current')],
                      g['gates'],flush=True)
            if stage=='confirm':
                save(ROOT/'pooled.json',dict(weights=sig,groups=groups(read('blind')+read('confirm'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=['hard','near','validation','blind','confirm','untuned'])
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    run(a.work,a.stages,a.workers)
