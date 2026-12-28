"""From-rest paired baseline and mutually exclusive Sense input sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .blend_samples import fresh, inputs, save
from .delta_eval import evaluate
from .grip_delta import ROOT as PRIOR, signatures as prior_signatures

ROOT=PRIOR.parent/'stair_sense'
SEED=7201750
FOCUS=('BL56','CHV26')
GUARDS=('CHL20','CHV46','BV38','HL0','HV36','CV64','blind-L33')


def archive():
    records={}
    for k in ('blind','confirm','hard'):
        d=json.loads((PRIOR/(k+'.json')).read_text())
        if d['weights']!=prior_signatures():
            raise ValueError('Delta weights changed')
        for r in d['rows']:
            if k!='hard' or r['name'] in FOCUS+GUARDS:
                records[r['name']]=r
    return records


def cases(stage):
    if stage in ('train','validation','blind','confirm','calibration'):
        offset,n,prefix=dict(train=(0,72,'ST'),validation=(2,32,'SD'),calibration=(10,20,'SK'),
                             blind=(4,96,'SX'),confirm=(6,96,'SR'))[stage]
        for c in fresh(SEED+offset,n=n):
            yield dict(c,batch=stage,name=prefix+('V' if c['group']=='moving' else 'L')+str(c['index']))
        return
    old=archive()
    if stage=='hard':
        for k in FOCUS+GUARDS:
            yield inputs(old[k])
        for k,r in old.items():
            if k not in FOCUS+GUARDS and not r['current']['passed']:
                yield inputs(r)
    elif stage=='near':
        rng=np.random.default_rng(SEED+8)
        for k in FOCUS:
            c=inputs(old[k])
            for i in range(16):
                d=c['domain'].copy()
                d['mu']+=rng.uniform(-.017,.017)
                d['damping']*=rng.uniform(.975,1.025)
                if 'low' in d:
                    d['low']+=rng.uniform(-.01,.01)
                    d['offset']+=rng.uniform(-.025,.025)
                yield dict(c,domain=d,batch=stage,name=f'{k}-{i}',
                           start=c['start']+rng.uniform(-.009,.009),end=c['end']+rng.uniform(-.011,.011),
                           onset_s=c['onset_s']+rng.uniform(-.06,.06),duration_s=c['duration_s']+rng.uniform(-.06,.06))
    elif stage=='partial':
        for k,r in old.items():
            if k not in FOCUS+GUARDS and r['current']['passed'] and r['current']['active_steps']<4:
                yield inputs(r)
    else:
        raise ValueError(stage)


def validate(rows,stage):
    for c,r in zip(cases(stage),rows,strict=True):
        if any(r[k]!=v for k,v in c.items()):
            raise ValueError('Changed input '+c['name'])


def baseline(c):
    r=evaluate(c)
    return dict(c,previous=r['current'],before=r['after'],prior=r['decisions'],
                old_force=r['new_force'],prior_choices=r['choices'],prior_forecasts=r['forecasts'],
                prior_transfer=r['transfer'],prior_requested=r['requested'],prior_moved=r['moved'])


def read_base(work,stage):
    d=json.loads((work/('baseline-'+stage+'.json')).read_text())
    if d['weights']!=prior_signatures():
        raise ValueError('Stale baseline')
    validate(d['rows'],stage)
    return d['rows']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    old=archive()
    sig=prior_signatures()
    with ProcessPoolExecutor(a.workers) as pool:
        for k in ('hard','near','validation','blind','confirm'):
            rows=[]
            for r in pool.map(baseline,cases(k)):
                if r['name'] in old:
                    ref=old[r['name']]
                    if r['previous']!=ref['current'] or r['old_force']!=ref['new_force'] or r['prior_choices']!=ref['choices']:
                        raise ValueError('Changed Delta trial '+r['name'])
                rows.append(r)
                if len(rows)%32==0 or r['name'] in FOCUS:
                    print(k,r['name'],len(rows),flush=True)
            if sig!=prior_signatures():
                raise ValueError('Policy changed')
            save(a.work/('baseline-'+k+'.json'),dict(weights=sig,rows=rows))
            print(k,len(rows),'complete',flush=True)
