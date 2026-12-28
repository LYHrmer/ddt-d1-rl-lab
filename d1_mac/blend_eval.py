"""Paired full-episode comparisons with a frozen gate and force heads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .blend_trials import read_base, simulate, validate
from .blend_samples import ROOT, save
from .grip_blend import Blend, signatures, model
from .test_phase import comparison
from .settle_diagnostics import paired

ARMS=('previous','current')
DISABLE=('fixed','traction','hold')
FORCES=('front','rear','front_brake','rear_brake','opposed','rear_share')


def evaluate(row):
    m,e,counts,j,choices=simulate(row,Blend)
    return dict(row,current=m,after=e,decisions=counts,new_force=j,choices=choices)


def dynamics(rows):
    decisions=[d for r in rows for d in r['choices']]
    result={}
    for name,predicate in [('all',lambda d: True),('high_risk',lambda d:d[7]>=.5),
                           ('low_risk',lambda d:d[7]<.5),
                           ('rear_supported',lambda d:d[9]-d[8]>.5),
                           ('front_supported',lambda d:d[8]-d[9]>.5)]:
        weights=np.array([d[2:5] for d in decisions if predicate(d)])
        if len(weights):
            result[name]=dict(n=len(weights),mean=weights.mean(0).tolist(),
                              std=weights.std(0).tolist(),p10=np.quantile(weights,.1,axis=0).tolist(),
                              p90=np.quantile(weights,.9,axis=0).tolist())
    return result


def components(j):
    if len(j)!=5 or min(j)<0 or not np.isfinite(j).all() or j[0]+j[1]<=0.:
        raise ValueError('Invalid traction impulse')
    return dict(zip(FORCES,[*j,j[1]/(j[0]+j[1])],strict=True))


def metric_pair(rows,func):
    return paired([[func(r,k) for k in ARMS] for r in rows])


def report(rows,*,gate_summary=dynamics):
    both=[r for r in rows if all(r[k]['passed'] for k in ARMS)]
    s=comparison(rows,ARMS)
    s['gates']=gate_summary(rows)
    for k,tag in zip(ARMS,('prior','decisions')):
        counts=np.sum([r[tag] for r in rows],axis=(0,1))
        s[k]['modes']=counts.tolist()
    s['rescued']=[r['name'] for r in rows if not r['previous']['passed'] and r['current']['passed']]
    s['lost']=[r['name'] for r in rows if r['previous']['passed'] and not r['current']['passed']]
    pairs=dict(passed=metric_pair(rows,lambda r,k:r[k]['passed']),
               active4=metric_pair(rows,lambda r,k:r[k]['passed'] and r[k]['active_steps']==4),
               all_rmse=metric_pair(rows,lambda r,k:r[k]['speed_rmse_mps']))
    if both:
        for metric in ('speed_rmse_mps','upward_Ns','peak_pitch_deg','batteryJ'):
            pairs[metric]=metric_pair(both,lambda r,k:r[k][metric])
        for metric in FORCES:
            pairs[metric]=metric_pair(both,lambda r,k:components(
                r['old_force' if k=='previous' else 'new_force'])[metric])
    s['paired']=pairs
    return s


def groups(rows):
    return {k:report([r for r in rows if k=='all' or r['group']==k])
            for k in ('all','fresh','moving')}


def read(stage):
    data=json.loads((ROOT/(stage+'.json')).read_text())
    if data['weights']!=signatures():
        raise ValueError('Stale trial results')
    validate(data['rows'],stage)
    return data['rows']


def pooled():
    rows=read('blind')+read('confirm')
    if len({tuple(sorted(r['domain'].items())) for r in rows})!=len(rows):
        raise ValueError('Repeated trial')
    return dict(weights=signatures(),groups=groups(rows))


def rerun(row,disable):
    if disable=='terminal':
        # Diagnostics only. Keep all three Horizon experts and the adaptive
        # gate, and zero only the additional long traction value.
        d=model()
        policy=dict(d,heads=dict(d['heads'],terminal=[[0.]*8]))
        m,_,counts,j,_=simulate(row,Blend,policy=policy)
    else:
        m,_,counts,j,_=simulate(row,Blend,disable=disable)
    return dict(name=row['name'],result=m,counts=counts,impulses=j)


def ablation(rows,disabled=DISABLE):
    arms=('current',*disabled)
    common=comparison(rows,arms)
    both=[r for r in rows if all(r[k]['passed'] for k in arms)]
    for k in arms:
        impulses=[components(r['forces'][k]) for r in both]
        common[k]['physical']={v:float(np.mean([a[v] for a in impulses])) for v in FORCES}
    return common


def run(work,stages,workers):
    sig=signatures()
    with ProcessPoolExecutor(workers) as pool:
        for stage in stages:
            if stage in ('ablation','terminal'):
                disabled=DISABLE if stage=='ablation' else ('terminal',)
                base=read('blind')
                rows=[dict(name=r['name'],current=r['current'],forces={'current':r['new_force']},
                           counts={'current':r['decisions']}) for r in base]
                for k in disabled:
                    for r,s in zip(rows,pool.map(partial(rerun,disable=k),base),strict=True):
                        if s['name']!=r['name']:
                            raise ValueError('Unmatched ablation')
                        r[k]=s['result']
                        r['forces'][k]=s['impulses']
                        r['counts'][k]=s['counts']
                    print(stage,k,sum(r[k]['passed'] for r in rows),flush=True)
                data=dict(weights=sig,rows=rows,common=ablation(rows,disabled))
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
                save(ROOT/'pooled.json',pooled())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=['hard','near','blind','confirm','ablation','terminal'])
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    run(args.work,args.stages,args.workers)
