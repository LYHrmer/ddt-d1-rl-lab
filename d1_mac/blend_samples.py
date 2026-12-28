"""From-rest, single-action counterfactuals on the frozen Horizon policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .grip_blend import Horizon, ROOT, PRIOR, prior_signatures
from .horizon_samples import collect, inputs, save, Session, apply_domain, fresh, Meter
from .conditional_replay import traction

FOCUS = ('HL0','HV36')
SEED = 4890310


def archive():
    results = {}
    for source,key in [('blind','current'),('confirmation','main'),('history','current')]:
        d = json.loads((PRIOR/(source+'.json')).read_text())
        if d['weights']!=prior_signatures():
            raise ValueError('Horizon model changed')
        for r in d['rows']:
            if source!='history' or r['name'] in ('CV64','blind-L33'):
                results[r['name']] = dict(inputs(r),reference=r[key])
    return results


def cases(split):
    if split in ('extra','validation','blind','confirm'):
        offset,n,tag = dict(extra=(0,44,'S'),validation=(2,40,'D'),
                            blind=(4,96,'B'),confirm=(6,96,'T'))[split]
        for c in fresh(SEED+offset,n=n):
            yield dict(c,batch=split,name=tag+('V' if c['group']=='moving' else 'L')+str(c['index']))
        return
    historical = archive()
    if split=='hard':
        for name in FOCUS:
            yield inputs(historical[name])
        for k,c in historical.items():
            if k not in FOCUS and (not c['reference']['passed'] or k in ('CV64','blind-L33')):
                yield inputs(c)
    elif split=='near':
        rng = np.random.default_rng(SEED+8)
        for name in FOCUS:
            c = inputs(historical[name])
            for i in range(18):
                d = c['domain'].copy()
                d['mu'] += rng.uniform(-.018,.018)
                d['damping'] *= rng.uniform(.975,1.025)
                if 'low' in d:
                    d['low'] += rng.uniform(-.012,.012)
                    d['offset'] += rng.uniform(-.028,.028)
                yield dict(c,batch=split,name=f'{name}-{i}',domain=d,
                           start=c['start']+rng.uniform(-.011,.011),
                           end=c['end']+rng.uniform(-.012,.012),
                           onset_s=c['onset_s']+rng.uniform(-.06,.06),
                           duration_s=c['duration_s']+rng.uniform(-.06,.06))
    elif split=='partial':
        for k,c in historical.items():
            if (k not in ('CV64','blind-L33') and c['reference']['passed']
                    and c['reference']['active_steps']!=4):
                yield inputs(c)
    else:
        raise ValueError(split)


class Probe(Horizon):
    force = seen = None

    def select(self,obs):
        if self.force is None:
            return super().select(obs)
        action,self.force = self.force,None
        self.seen = obs
        # Future decisions must condition on the actual intervened action.
        k=action[1]
        self.recent_bias = .6*self.recent_bias+.4*((k==2)-(k==3))
        return action


class ForceAudit:
    """Integrate per-axle tangential forces at 500 Hz outside the policy."""
    def __init__(self):
        self.j = np.zeros(5)

    def __call__(self,p,edges):
        if edges[0][0]-.5<=p.d.qpos[0]<=edges[-1][0]+.5:
            f,r = traction(p)*p.m.opt.timestep
            # Front and rear propulsion, braking, opposing force between axles.
            self.j += (max(f,0.),max(r,0.),max(-f,0.),max(-r,0.),
                       min(abs(f),abs(r)) if f*r<0 else 0.)


class Impulses(Meter):
    def __init__(self,s):
        super().__init__(s)
        self.forces = ForceAudit()

    def __call__(self,p,act):
        super().__call__(p,act)
        self.forces(p,self.edges)


def start(c):
    s = Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip = Probe()
    Impulses(s)
    return s


def difference(m):
    before = m.forces.j.copy()
    return lambda: dict(impulses=(m.forces.j-before).tolist())


def schedule(c,n):
    if c['name'] in FOCUS:
        return list(range(n))
    rng = np.random.default_rng(SEED+sum((i+1)*ord(k) for i,k in enumerate(c['name'])))
    count = 1 if c['batch']=='extra' else 2
    return sorted(rng.choice(n,min(n,count),replace=False).tolist())


def run(c):
    return collect(c,start_session=start,schedule=schedule,extra=difference)


def read(work,key):
    d = json.loads((work/(key+'.json')).read_text())
    if d['weights']!=prior_signatures() or [x['case'] for x in d['trials']]!=list(cases(key)):
        raise ValueError('Stale intervention data')
    return d['trials']


def batch(work,splits,workers):
    work.mkdir(exist_ok=True,parents=True)
    baseline = archive()
    sig = prior_signatures()
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            jobs = list(cases(split))
            trials = []
            for r in pool.map(run,jobs):
                name=r['case']['name']
                if name in baseline:
                    ref=baseline[name]['reference']
                    if (r['state']!=ref['state'] or r['active']!=ref['active_steps']
                            or abs(r['edge']-ref['upward_Ns'])>1.e-8):
                        raise ValueError('Changed Horizon trajectory '+name)
                trials.append(r)
                if name in FOCUS:
                    save(work/(name+'.json'),r)
                if len(trials)%8==0 or len(trials)==len(jobs) or name in FOCUS:
                    print(split,name,len(trials),sum(len(t['rows']) for t in trials),flush=True)
            if sig!=prior_signatures():
                raise ValueError('Horizon changed')
            save(work/(split+'.json'),dict(weights=sig,trials=trials))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('splits',nargs='+',choices=['hard','near','partial','extra'])
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    batch(args.work,args.splits,args.workers)
