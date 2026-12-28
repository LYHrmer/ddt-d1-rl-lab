"""From-rest paired Delta evaluations, calibration, engagement and interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .delta_cases import read_base, validate, save, cases
from .blend_eval import report, ablation, ARMS
from .chain_eval import evaluate as drive
from .grip_delta import ROOT, Delta, signatures, NEUTRAL, ACTIONS

DISABLE=('uncertainty','discrete','neutral')


def evaluate(row,disable=None):
    return drive(row,disable,actor=Delta,details=lambda g:(*g.delta_action,g.traction_std))


def dynamics(rows):
    cmds=[]
    predictions=[]
    old=[]
    for r in rows:
        for d,(_,_,actual,full) in zip(r['choices'],r['forecasts'],strict=True):
            cmds.append(tuple(d[10:13]))
            if full:
                predictions.append((d[4],actual,d[13],cmds[-1]!=NEUTRAL))
        for d,(_,_,actual,full) in zip(r['prior_choices'],r['prior_forecasts'],strict=True):
            if full:
                old.append(d[4]-actual)
    mu,y,std,on=np.array(predictions).T
    def err(z):
        return dict(n=len(z),mae=float(np.mean(abs(z))),rmse=float(np.sqrt(np.mean(z*z))),
                    bias=float(np.mean(z)))
    def reliability(ids):
        if not np.any(ids):
            return None
        width=std[ids]
        diff=mu[ids]-y[ids]
        return dict(**err(diff),mean_std=float(width.mean()),
                    coverage90=float(np.mean(abs(diff)<=1.644854*width)))
    cut=np.median(std)
    return dict(n=len(cmds),changed=sum(a!=NEUTRAL for a in cmds),
                off_grid=sum(a not in ACTIONS for a in cmds),unique=len(set(cmds)),
                torque=sum(a[2]>=0. for a in cmds),rates=sum(a[0]!=0. or a[1]!=0. for a in cmds),
                prior=err(np.array(old)),model=reliability(std>0.),applied=reliability(on>0.),
                low=reliability(std<=cut),high=reliability(std>cut),cut=float(cut),
                requested=sum(r['requested'] for r in rows),moved=sum(r['moved'] for r in rows),
                transfer=sum(r['transfer'] for r in rows))


def groups(rows):
    return {k:report([r for r in rows if k=='all' or r['group']==k],gate_summary=dynamics)
            for k in ('all','fresh','moving')}


def read(stage):
    d=json.loads((ROOT/(stage+'.json')).read_text())
    if d['weights']!=signatures():
        raise ValueError('Stale trial results')
    validate(d['rows'],stage)
    return d['rows']


def check_splits():
    seen=set()
    for stage in ('hard','near','partial','train','calibration','validation','blind','confirm'):
        for c in cases(stage):
            key=tuple(sorted(c['domain'].items()))
            if key in seen:
                raise ValueError('Overlapping dynamics '+c['name'])
            seen.add(key)
    return len(seen)


def interventions(pool,sig):
    base=read('blind')
    rows=[dict(name=r['name'],current=r['current'],forces={'current':r['new_force']},
               counts={'current':r['decisions']}) for r in base]
    for k in DISABLE:
        for r,s in zip(rows,pool.map(partial(evaluate,disable=k),base),strict=True):
            if s['name']!=r['name'] or (k=='neutral' and (s['requested'] or s['transfer'])):
                raise ValueError('Invalid intervention')
            if k=='discrete' and any(tuple(d[10:13]) not in ACTIONS for d in s['choices']):
                raise ValueError('Invalid discrete ablation')
            r[k]=s['current']
            r['forces'][k]=s['new_force']
            r['counts'][k]=s['decisions']
        print('ablation',k,sum(r[k]['passed'] for r in rows),flush=True)
    return dict(weights=sig,rows=rows,common=ablation(rows,DISABLE))


def run(work,stages,workers):
    sig=signatures()
    print('Distinct domains',check_splits(),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for stage in stages:
            if stage=='ablation':
                data=interventions(pool,sig)
            else:
                rows=[]
                for r in pool.map(evaluate,read_base(work,stage)):
                    rows.append(r)
                    if len(rows)%48==0:
                        print(stage,len(rows),flush=True)
                validate(rows,stage)
                data=dict(weights=sig,rows=rows,groups=groups(rows))
                s=data['groups']['all']
                print(stage,[(s[k]['passed'],s[k]['active4']) for k in ARMS],flush=True)
            if sig!=signatures():
                raise ValueError('Changed policy')
            save(ROOT/(stage+'.json'),data)
            if stage=='confirm':
                save(ROOT/'pooled.json',dict(weights=sig,groups=groups(read('blind')+read('confirm'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=['hard','near','blind','confirm','ablation'])
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    run(a.work,a.stages,a.workers)
