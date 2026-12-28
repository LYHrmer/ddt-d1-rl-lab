"""Collect continuous wheel-action trajectories. No state resets at decision boundaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from .chain_cases import cases, SEED, FOCUS, prior_signatures, save
from .chain_drive import Drive, ACTIONS, OBS
from .horizon_samples import Session, apply_domain, Meter, road, advance, SPEC, DT
from .conditional_replay import traction


class Observer(Meter):
    """Simulation-only reward/forecast labels. Never read by the actor."""
    def __init__(self,session):
        super().__init__(session)
        self.j=np.zeros(6)
        self.commands=[]

    def __call__(self,p,act):
        super().__call__(p,act)
        f,r=traction(p)*p.m.opt.timestep
        self.j+=max(0.,min(f,f+r)),max(0.,f),max(0.,r),max(0.,-f),max(0.,-r),(
            min(abs(f),abs(r)) if f*r<0. else 0.)


class Explore(Drive):
    def __init__(self,seed,plan,actor=None):
        self.rng=np.random.default_rng(seed)
        self.plan=plan
        self.policy_actor=actor
        self.n=0
        super().__init__()

    def choose_motor(self,state):
        i=self.n
        self.n+=1
        if self.policy_actor is not None and (self.plan==-3 or self.rng.random()>.25):
            return self.policy_actor.choose_motor(state)
        if self.plan>=0:
            action=self.plan
        elif self.plan==-2 and i and self.rng.random()<.5:
            action=self.chain_action
        else:
            action=int(self.rng.integers(len(ACTIONS)))
        return action,0.,0.


def rollout(c,g):
    s=Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip=g
    m=Observer(s)
    surf=road(c['domain'])
    starts=[]
    path=[]
    for i in range(SPEC['ticks']):
        target=advance(s,c,i,surf)
        if g.decision is not None:
            starts.append(dict(tick=i,obs=g.chain_state,action=g.chain_action,
                               predicted=g.front_prediction,value=g.chain_value))
        status=m.stop(s,i)
        path.append([float(s.p.d.qpos[0]),float(s.p.d.qvel[0]),target,
                     s.p.pitch(),m.support(),m.active(),*m.j,s.p.transferred])
        if status:
            break
    z=np.asarray(path)
    sums=np.vstack((np.zeros(7),z[:,[4,6,7,8,9,10,11]]))
    for j,r in enumerate(starts):
        start=r['tick']
        stop=starts[j+1]['tick'] if j+1<len(starts) else len(z)
        end=min(start+10,len(z))
        v=z[start:stop]
        support,useful,front,rear,bf,br,opposed=sums[stop]-sums[start]
        dx=v[-1,0]-(z[start-1,0] if start else 0.)
        r.update(steps=stop-start,front_target=float(sums[end,1]-sums[start,1]),
                 complete=end-start==10,distance=float(dx),
                 peak=float(np.max(abs(v[:,3]))),error=float(np.sum(abs(v[:,1]-v[:,2]))*DT),
                 reverse=float(np.maximum(-v[:,1],0.).sum()*DT),edge=float(support),
                 lifts=int(v[-1,5]-(z[start-1,5] if start else 0.)),
                 usable=float(useful),front=float(front),rear=float(rear),braking=float(bf+br),
                 opposed=float(opposed),transfer=float(v[:,12].sum()))
    return dict(name=c['name'],state=status,ticks=len(path),edge=m.support(),active=m.active(),
                peak=float(np.degrees(abs(z[:,3]).max())),rows=starts)


def run(job):
    c,plan,seed=job
    if plan<=-3:
        from .grip_chain import Chain
        actor=Chain(params=POLICY)
    else:
        actor=None
    r=rollout(c,Explore(seed,plan,actor))
    return dict(r,plan=plan,seed=seed)


def jobs(stage):
    train=sum([list(cases(k)) for k in ('hard','near','partial','train')],[])
    rng=np.random.default_rng(SEED+100)
    for i,c in enumerate(train):
        name=c['name']
        if stage=='sweep':
            if name not in FOCUS:continue
            options=range(len(ACTIONS))
        elif stage=='explore':
            n=28 if name in FOCUS else (7 if c['batch'] not in ('near','train') else 4)
            options=[-1 if j%2==0 else -2 for j in range(n)]
        elif stage=='refresh':
            options=[-3,-4,-4] if c['batch']!='train' else [-3,-4]
        else:
            raise ValueError(stage)
        for option in options:
            yield c,option,int(rng.integers(1<<30))


def prepare(source):
    global POLICY
    POLICY=source


def collect(work,stage,workers):
    work.mkdir(exist_ok=True,parents=True)
    sig=prior_signatures()
    items=list(jobs(stage))
    source=json.loads((work/'first.json').read_text()) if stage=='refresh' else None
    rows=[]
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(source,)) as pool:
        for r in pool.map(run,items):
            rows.append(r)
            if stage=='sweep' or len(rows)%64==0:
                print(stage,len(rows),r['name'],r['plan'],r['state'],r['active'],round(r['edge'],2),
                      round(sum(m['transfer'] for m in r['rows']),3),flush=True)
    if sig!=prior_signatures():
        raise ValueError('Stale baseline')
    print(stage,len(rows),'decisions',sum(len(r['rows']) for r in rows),flush=True)
    save(work/(stage+'.json'),dict(weights=sig,source=source,episodes=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=('sweep','explore','refresh'))
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    for k in a.stages:
        collect(a.work,k,a.workers)
