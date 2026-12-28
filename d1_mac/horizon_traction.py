"""Independent force audit on the same preselected 48 test routes as the branch probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import numpy as np

from .conditional_replay import traction
from .grip_horizon import Horizon, signatures
from .horizon_samples import (ROOT, FOCUS, Conditional, SPEC, Session, apply_domain, cases,
                              advance, road, Meter, save, prior_signatures)
from .settle_diagnostics import paired


class ForceMeter(Meter):
    def __init__(self,s):
        super().__init__(s)
        self.controller = s.grip
        self.region = np.zeros(2)
        self.recovery = np.zeros(2)

    def __call__(self,p,act):
        super().__call__(p,act)
        if self.edges[0][0]-.5<=p.d.qpos[0]<=self.edges[-1][0]+.5:
            # Integral of positive axle-net tangential force along world X.
            # Neither normal impact nor negative braking cancels propulsion.
            impulse = p.m.opt.timestep*np.maximum(traction(p),0.)
            self.region += impulse
            if self.controller.in_recovery:
                self.recovery += impulse


def measure(c,actor):
    s=Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip=actor()
    meter=ForceMeter(s)
    surface=road(c['domain'])
    for i in range(SPEC['ticks']):
        advance(s,c,i,surface)
        state=meter.stop(s,i)
        if state:
            break
    return dict(name=c['name'],state=state,active=meter.active(),edge=meter.support(),
                region=meter.region.tolist(),recovery=meter.recovery.tolist())


def report(rows):
    result={}
    for phase in ('region','recovery'):
        z=np.array([[r[k][phase] for k in ('previous','current')] for r in rows])
        nz=z.sum(2)
        mask=(nz>1.e-9).all(axis=1)&np.array([r['current']['state']==r['previous']['state']=='finish'
                                               for r in rows])
        result[phase]=dict(front=paired(z[mask,:,0]),rear=paired(z[mask,:,1]),
                           share=paired(z[mask,:,1]/nz[mask]))
    return result


def check(rows):
    trials={}
    for source in ('blind','history'):
        d=json.loads((ROOT/(source+'.json')).read_text())
        if d['weights']!=signatures():
            raise ValueError('Stale steering weights')
        trials.update({r['name']:r for r in d['rows']})
    for r in rows:
        for key in ('previous','current'):
            m=trials[r['name']][key]
            v=r[key]
            if (v['name']!=r['name'] or v['state']!=m['state'] or v['active']!=m['active_steps']
                    or abs(v['edge']-m['upward_Ns'])>1.e-8):
                raise ValueError('Changed trajectory '+r['name'])


def run(work,stage,workers):
    jobs = [*cases('probe'),*list(cases('history'))[:2]]
    if stage!='report':
        prior = stage=='previous'
        weights = prior_signatures() if prior else signatures()
        with ProcessPoolExecutor(workers) as pool:
            rows=list(pool.map(partial(measure,actor=Conditional if prior else Horizon),jobs))
        save(work/('force-'+stage+'.json'),dict(weights=weights,rows=rows))
        return
    records=[dict(name=c['name']) for c in jobs]
    for k,weights in [('previous',prior_signatures()),('current',signatures())]:
        d=json.loads((work/('force-'+k+'.json')).read_text())
        if d['weights']!=weights:
            raise ValueError('Stale force runs')
        for r,v in zip(records,d['rows'],strict=True):
            r[k]=v
    check(records)
    metrics=report([r for r in records if r['name'] not in FOCUS])
    save(ROOT/'traction.json',dict(weights=signatures(),metrics=metrics,rows=records))
    print(metrics)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stage',choices=('previous','current','report'))
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    run(args.work,args.stage,args.workers)
