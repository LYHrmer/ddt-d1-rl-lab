"""Matched Quad and Traction trials. Ground truth is used for scoring only."""
import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from . import quad_audit
from .quad_world import COURSES
from .traction_policy import FILE, INIT


class Slip:
    """Force-weighted relative contact velocity along the wheel axle.
    Evaluate both rigid bodies at the same world point, including moving rocks.
    """
    def __init__(self):
        self.impulse,self.energy=0.,0.
        self.buf=np.empty(6)
        self.jac=None

    def sample(self,p):
        m,d=p.m,p.d
        if self.jac is None:
            self.jac=np.empty((3,m.nv))
        for i,c in enumerate(d.contact):
            a,b=c.geom
            if c.efc_address<0 or (a not in p.w and b not in p.w):
                continue
            mj.mj_contactForce(m,d,i,self.buf)
            fn=self.buf[0]
            if fn<=0:
                continue
            wheel=a if a in p.w else b
            axis=d.geom_xmat[wheel,2::3]
            dv=0.
            for g,sign in ((a,1.),(b,-1.)):
                body=m.geom_bodyid[g]
                if body:
                    mj.mj_jac(m,d,self.jac,None,c.pos,body)
                    dv+=sign*float(axis @ (self.jac @ d.qvel))
            self.energy+=fn*dv**2
            self.impulse+=fn


def run(name,seed=0,speed=.6,*,mode='new',weights=None,callback=None,detail=True,
        relay=False,relay_weights=None,switches=(),stride=False,stride_weights=None,
        tempo=False,tempo_weights=None,support=False,support_weights=None,
        use_range=False,range_weights=None):
    if mode not in ('old','new','no_contact','init'):
        raise ValueError('Unknown policy')
    stone=name in ('quad_cross','quad_rocks')
    slip=Slip()
    vy2=[]
    corrections=[]
    def record(s):
        if callback:
            callback(s)
        p=s.p
        if stone and 1.55<=p.d.qpos[0]<6.95:
            r=p.d.xmat[p.b]
            vx,vy=p.d.qvel[:2]
            vy2.append(((r[0]*vy-r[3]*vx)/max(.25,math.hypot(r[0],r[3])))**2)
            if detail:
                slip.sample(p)
        corrections.append(tuple(s.quad.correction))
    r=quad_audit.run(name,seed,speed,traction=mode!='old',feedback=mode!='no_contact',
                     traction_weights=INIT if mode=='init' else weights,callback=record,
                     tempo=tempo,tempo_weights=tempo_weights,
                     support=support,support_weights=support_weights,
                     use_range=use_range,range_weights=range_weights,
                     stride=stride,stride_weights=stride_weights,
                     relay=relay,relay_weights=relay_weights,switches=switches)
    mm=1000*np.abs(corrections)
    r.update(early=sum(e['early'] for e in r['events']),
             lateral_rms_mps=math.sqrt(sum(vy2)/len(vy2)) if vy2 else None,
             slip_rms_mps=float(math.sqrt(slip.energy/slip.impulse)) if slip.impulse else None,
             rear_max_mm=float(mm.max()),rear_updates=int((mm>.1).sum()))
    return r


FRESH=tuple(range(46101,46113))
ARMS=('old','no_contact','new')


def summarize(rows):
    stats=quad_audit.summary(rows)
    for key in ('slip_rms_mps','lateral_rms_mps','yaw_deg','max_y_m','rear_max_mm','rear_updates'):
        valid=[r[key] for r in rows if r[key] is not None]
        stats['all_'+key]=float(np.mean(valid)) if valid else None
    return stats


def evaluate_one(task):
    n,k,v,mode=task
    return run(n,k,v,mode=mode)


def checks():
    return {key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in
            [('quad_sha256',quad_audit.FILE),('traction_sha256',FILE)]}


def evaluate(path,jobs):
    start=perf_counter()
    hashes=checks()
    routes=lambda seeds:[(n,k,.60) for k in seeds for n in COURSES]
    groups={'default':routes([0]),'regression':routes(quad_audit.FINAL),
            'independent':routes(FRESH),
            'speed':[(n,k,v) for k in range(43201,43205) for v in (.52,.68) for n in COURSES]}
    result={}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for label,schedule in groups.items():
            arms=ARMS if label!='speed' else ('old','new')
            tasks=[(*case,arm) for case in schedule for arm in arms]
            rows=list(pool.map(evaluate_one,tasks))
            cases=[dict(zip(arms,rows[i:i+len(arms)],strict=True)) for i in range(0,len(rows),len(arms))]
            for case in cases:
                if len({r['layout'] for r in case.values()})!=1:
                    raise ValueError('Unpaired geometry')
            stats={}
            for name in (*COURSES,'total'):
                stats[name]={arm:summarize([r[arm] for r in cases if name=='total' or r[arm]['name']==name])
                             for arm in arms}
            result[label]=dict(stats=stats,cases=cases)
            print(label,[(k,v['passed'],v['stable'],v['early'],v['targets']) for k,v in stats['total'].items()],
                  round(perf_counter()-start,1),flush=True)
    if checks()!=hashes:
        raise ValueError('Weights changed during evaluation')
    report=dict(**hashes,elapsed_s=perf_counter()-start,jobs=jobs,physics_hz=500,sample_hz=50,
                stable='Finish, peak |pitch| and |roll| < 12 deg, |yaw| < 15 deg and |y| < 0.20 m',
                slip='Per-run normal force weighted RMS relative lateral velocity at wheel contacts '
                     'in the stone section (x from 1.55 to 6.95 m), sampled at 50 Hz',
                groups=result)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    evaluate(args.out,args.jobs)
