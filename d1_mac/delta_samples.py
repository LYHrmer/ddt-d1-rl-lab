"""Counterfactual rollouts from identical D1 states and a matched continuation policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import numpy as np

from .chain_drive import ACTIONS
from .chain_samples import Observer, Session, apply_domain, road, advance, SPEC, DT
from .delta_cases import SEED, FOCUS, read_base, save, prior_signatures
from .grip_chain import Chain

NEUTRAL=ACTIONS[0]
STAGES=('hard','near','partial','train')


class Trial(Chain):
    forced=None
    coast=False

    def motor_command(self):
        return self.executed

    def choose_motor(self,state):
        k,q,j=super().choose_motor(state)
        self.context=tuple(map(float,(*state,*ACTIONS[k],q,j)))
        self.executed=NEUTRAL if self.coast else ACTIONS[k]
        if self.forced is not None:
            self.executed=self.forced
            self.forced=None
        return k,q,j


def initial(c):
    s=Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip=Trial()
    Observer(s)
    return s


def fork(s):
    """Rebind the confidence map's identity index to the cloned tracks."""
    clone=deepcopy(s)
    terrain=clone.driver.map
    terrain.history={id(t):(t,v) for t,v in terrain.history.values()}
    return clone


def branch(s,c,start,action,surface,coast=True):
    m=s.sensors.record
    p=s.p
    s.grip.forced=action
    s.grip.coast=coast
    j=m.j.copy()
    x=float(p.d.qpos[0])
    error=reverse=peak=0.
    realized=None
    edge=m.support()
    front=rear=0.
    for i in range(start,SPEC['ticks']):
        target=advance(s,c,i,surface)
        if start==i:
            if s.grip.decision is None or s.grip.forced is not None:
                raise ValueError('Decision did not fire')
            context=s.grip.context
            executed=s.grip.executed
        v=float(p.d.qvel[0])
        error+=abs(v-target)*DT
        reverse+=max(-v,0.)*DT
        peak=max(peak,abs(p.pitch()))
        if i==start+9:
            realized=float(m.j[0]-j[0])
        state=m.stop(s,i)
        if state:
            break
    useful,front,rear,bf,br,opposed=m.j-j
    return context,dict(action=executed,front_target=realized,steps=i-start+1,
                distance=float(p.d.qpos[0]-x),error=error,reverse=reverse,peak=peak,
                active=m.active(),state=state,edge=m.support()-edge,total_edge=m.support(),
                useful=useful,front=front,rear=rear,brake=bf+br,opposed=opposed)


def samples(rng,teacher):
    # Reuse the undisturbed response as the per-state reference. Include both
    # signs of rate perturbations and independent changes to the split.
    alt=teacher if teacher!=NEUTRAL else ACTIONS[1+rng.integers(len(ACTIONS)-1)]
    f,r=rng.uniform(-1.30,1.30,2)
    split=rng.uniform(.23,.77)
    yield from (NEUTRAL,alt,(f,r,split),(-f,-r,1.-split),
                (0.,0.,split),(f,r,-1.),tuple(rng.uniform([-1.3,-1.3,.23],[1.3,1.3,.77])))


def run(job):
    c,indices,seed=job
    rng=np.random.default_rng(seed)
    surface=road(c['domain'])
    s=initial(c)
    ticks=[c['prior_forecasts'][k][0] for k in indices]
    results=[]
    for i in range(max(ticks)+1):
        if i in ticks:
            index=indices[ticks.index(i)]
            teacher=ACTIONS[c['prior_choices'][index][2]]
            actions=list(samples(rng,teacher))
            # Every branch shares the entire prefix and motor FIFO. The
            # continuation after the single intervention is always Blend.
            obs=None
            branches=[]
            for a in actions:
                x,t=branch(fork(s),c,i,a,surface)
                if obs is not None and obs!=x:
                    raise ValueError('Prefix changed')
                obs=x
                branches.append(t)
            results.append(dict(name=c['name'],tick=i,index=index,obs=obs,branches=branches))
        advance(s,c,i,surface)
        if i in ticks:
            if s.grip.context!=obs or ACTIONS[s.grip.chain_action]!=teacher:
                raise ValueError('Source observation changed')
            # Same physical result on repeating the original motor command
            # until the next decision (only compare uninterrupted windows).
            k=indices[ticks.index(i)]
            marks=c['prior_forecasts']
            if marks[k][3] and (k+1==len(marks) or marks[k+1][0]-i>=10):
                actual=branches[int(teacher!=NEUTRAL)]['front_target']
                if abs(actual-marks[k][2])>1.e-8:
                    raise ValueError('Mismatch in archived front impulse')
        if s.sensors.record.stop(s,i):
            raise ValueError('Truncated prefix')
    return results


def jobs(work,stage):
    if stage not in STAGES:
        raise ValueError('Unexpected training split')
    rng=np.random.default_rng(SEED+30+STAGES.index(stage))
    for c in read_base(work,stage):
        n=len(c['prior_choices'])
        if n==0:
            continue
        if c['name'] in FOCUS:
            ids=list(range(n))
        else:
            # Early contact, a high-load or high-risk interval, and a
            # random decision. Include ordinary as well as failure states.
            candidates=sorted(range(n),key=lambda j:c['prior_forecasts'][j][2],reverse=True)
            ids=[int(rng.integers(min(3,n))),int(rng.choice(candidates[:min(n,3)]))]
            if stage in ('hard','near'):
                ids.extend([0,int(rng.integers(n))])
            ids=sorted(set(ids))
        yield c,ids,int(rng.integers(2**31))


def collect(work,stages,workers):
    sig=prior_signatures()
    with ProcessPoolExecutor(workers) as pool:
        for k in stages:
            rows=[]
            for i,v in enumerate(pool.map(run,jobs(work,k))):
                rows.extend(v)
                if i<2 or (i+1)%10==0:
                    print(k,i+1,len(rows),v[0]['name'],flush=True)
            if sig!=prior_signatures():
                raise ValueError('Changed parent')
            save(work/('rollouts-'+k+'.json'),dict(weights=sig,tracks_reindexed=True,rows=rows))
            print(k,len(rows),'completed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('stages',nargs='+',choices=STAGES)
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    collect(a.work,a.stages,a.workers)
