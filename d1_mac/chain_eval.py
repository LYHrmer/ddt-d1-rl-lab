"""Paired Chain rollouts, realized front impulse and locked-policy interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .chain_cases import read_base, validate, save, cases
from .effect_cases import audit
from .blend_eval import report, ablation, ARMS
from .blend_samples import ForceAudit
from .conditional_replay import traction
from .grip_chain import ROOT, Chain, signatures, N
from .step_env import SERVO_STEPS, SUBSTEPS

DISABLE=('single','capacity','torque','rate')
STRIDE=SERVO_STEPS*SUBSTEPS


class Meter(ForceAudit):
    def __init__(self):
        super().__init__()
        self.front=[0.]
        self.transfer=0.
        self.requested=0
        self.moved=0

    def __call__(self,p,edges):
        super().__call__(p,edges)
        f,r=traction(p)*p.m.opt.timestep
        self.front.append(self.front[-1]+max(0.,min(f,f+r)))
        if (len(self.front)-1)%STRIDE==0:
            self.transfer+=p.transferred
            self.requested+=int(p.applied_share is not None)
            self.moved+=int(p.transferred>0.)


def evaluate(row,disable=None,*,actor=Chain,details=None,meter=None):
    if meter is None:
        meter=Meter()
    choices=[]
    marks=[]
    class Logged(actor):
        def select(self,obs):
            p,k=super().select(obs)
            choices.append([p,k,self.chain_action,self.chain_value,self.front_prediction,
                            *self.blend_weights,*self.traction_values])
            if details is not None:
                choices[-1].extend(details(self))
            marks.append((len(meter.front)-1,obs[15]))
            return p,k
    m,e=audit(row,Logged,force_audit=meter,disable=disable)
    counts=[[0]*4 for _ in range(2)]
    forecasts=[]
    for (p,k,*_),(start,contact) in zip(choices,marks,strict=True):
        counts[p][k]+=1
        end=min(start+10*STRIDE,len(meter.front)-1)
        if start%STRIDE or end<=start:
            raise ValueError('Decision not aligned with plant')
        forecasts.append([start//STRIDE,float(contact),meter.front[end]-meter.front[start],
                          end-start==10*STRIDE])
    return dict(row,current=m,after=e,decisions=counts,new_force=meter.j.tolist(),choices=choices,
                forecasts=forecasts,transfer=meter.transfer,requested=meter.requested,moved=meter.moved)


def dynamics(rows):
    ref=json.loads((ROOT/'training.json').read_text())['baseline']
    preds=[]
    counts=np.zeros(N,dtype=int)
    for r in rows:
        for d,(_,contact,actual,full) in zip(r['choices'],r['forecasts'],strict=True):
            counts[d[2]]+=1
            if full:
                preds.append((actual,d[4],ref[min(int(4*contact),3)]))
    y,p,b=np.array(preds).T
    def error(z):
        return dict(mae=float(np.mean(abs(z-y))),rmse=float(np.sqrt(np.mean((z-y)**2))),
                    bias=float(np.mean(z-y)))
    return dict(counts=counts.tolist(),full=len(y),mean=float(y.mean()),model=error(p),
                contact_only=error(b),transfer=sum(r['transfer'] for r in rows),
                requested=sum(r['requested'] for r in rows),moved=sum(r['moved'] for r in rows))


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
    for stage in ('hard','near','partial','train','validation','blind','confirm'):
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
            if s['name']!=r['name'] or (k=='torque' and (s['requested'] or s['transfer'])):
                raise ValueError('Invalid intervention')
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
