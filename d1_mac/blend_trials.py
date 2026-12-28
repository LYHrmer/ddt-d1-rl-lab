"""Matched full-episode driver and 500 Hz force recorder for Blend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .blend_samples import Horizon, cases, archive, save, ForceAudit, prior_signatures
from .effect_cases import audit


def simulate(c,actor,**kw):
    meter = ForceAudit()
    decisions = []
    class Logged(actor):
        def select(self,obs):
            p,k = super().select(obs)
            d = [p,k]
            if hasattr(self,'blend_weights'):
                d += [*self.blend_weights,*self.traction_values,obs[9],obs[15],obs[16]]
            decisions.append(d)
            return p,k
    m,e = audit(c,Logged,force_audit=meter,**kw)
    counts = [[0]*4 for _ in range(2)]
    for p,k,*_ in decisions:
        counts[p][k]+=1
    return m,e,counts,meter.j.tolist(),decisions


def baseline(c):
    m,e,counts,impulses,_ = simulate(c,Horizon)
    return dict(c,previous=m,before=e,prior=counts,old_force=impulses)


def validate(rows,stage):
    for r,c in zip(rows,cases(stage),strict=True):
        if any(r[k]!=v for k,v in c.items()):
            raise ValueError('Changed trial '+c['name'])


def read_base(work,stage):
    data=json.loads((work/('baseline-'+stage+'.json')).read_text())
    if data['weights']!=prior_signatures():
        raise ValueError('Stale Horizon reference')
    validate(data['rows'],stage)
    return data['rows']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=['hard','validation','near','blind','confirm'])
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    old=archive()
    sig=prior_signatures()
    with ProcessPoolExecutor(args.workers) as pool:
        for stage in args.stages:
            rows=[]
            for r in pool.map(baseline,cases(stage)):
                if r['name'] in old and r['previous']!=old[r['name']]['reference']:
                    raise ValueError('Did not reproduce previous release '+r['name'])
                rows.append(r)
                if len(rows)%32==0:
                    print(stage,len(rows),flush=True)
            if prior_signatures()!=sig:
                raise ValueError('Model changed')
            save(args.work/('baseline-'+stage+'.json'),dict(weights=sig,rows=rows))
            print(stage,len(rows),'complete',flush=True)
