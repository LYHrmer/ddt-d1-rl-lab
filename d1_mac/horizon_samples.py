"""Measure three returns in one continuous matched rollout, including the real finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from .conditional_actions import ARMS, ROOT as PREVIOUS
from .effect_cases import KEYS
from .grip_conditional import Conditional, signatures as prior_signatures
from .grip_split_value import POSE, DRIVE
from .select_phase import save
from .split_audit import SupportAudit
from .split_value_samples import Session, SPEC, DT, advance, apply_domain, fresh, road

ROOT = PREVIOUS.parent/'stair_horizon'
SEED = 4709251
TICKS = (20,60)
WINDOWS = ('400ms','1200ms','finish')
FOCUS = ('CV64','blind-L33')


def historical():
    rows = {}
    for group in ('archive','blind','neighbours'):
        for r in json.loads((PREVIOUS/(group+'.json')).read_text())['rows']:
            if r['name'] in rows:
                raise ValueError('Duplicate route')
            rows[r['name']] = r
    return rows


def inputs(r):
    return {k:r[k] for k in (*KEYS,'name')}


def cases(split):
    if split=='probe':
        # Fixed subsample of the independent evaluation inputs, before
        # measuring any outcomes. Use only for post-fit horizon diagnostics.
        yield from (c for c in cases('blind') if c['index']%4==0)
        return
    if split in ('validation','blind','extra'):
        seed,n,tag = {'extra':(SEED,48,'E'),'validation':(SEED+2,40,'A'),
                      'blind':(SEED+4,96,'H')}[split]
        for c in fresh(seed,n=n):
            yield dict(c,name=tag+('V' if c['group']=='moving' else 'L')+str(c['index']),batch=split)
        return
    base = historical()
    if split=='history':
        for name in FOCUS:
            yield inputs(base[name])
        for name,r in base.items():
            if name not in FOCUS and (not r['current']['passed'] or name.startswith('near-CV64-')):
                yield inputs(r)
        return
    if split!='near':
        raise ValueError(split)
    rng = np.random.default_rng(SEED+7)
    # Keep the previous neighbourhood intact. Add a second family centred on L33,
    # and new timing, entry velocity and contact variations for other failures.
    for r in cases('history'):
        if r['name'].startswith('near-'):
            continue
        for i in range(16 if r['name']=='blind-L33' else 8 if r['name']=='CV64' else 1):
            d = r['domain'].copy()
            d['mu'] += rng.uniform(-.012,.012)
            d['damping'] *= rng.uniform(.975,1.025)
            if 'low' in d:
                d['low'] += rng.uniform(-.008,.008)
                d['offset'] += rng.uniform(-.02,.02)
            yield dict(r,name=f"around-{r['name']}-{i}",parent=r['name'],domain=d,
                       start=r['start']+rng.uniform(-.007,.007),end=r['end']+rng.uniform(-.008,.008),
                       onset_s=r['onset_s']+rng.uniform(-.04,.04),
                       duration_s=r['duration_s']+rng.uniform(-.05,.05))


class Probe(Conditional):
    force = None
    seen = None

    def select(self, obs):
        if self.force is None:
            return super().select(obs)
        self.seen = obs
        action,self.force = self.force,None
        return action


class Meter:
    """A bound recorder copies with the simulator, including contact history."""
    def __init__(self,s):
        profile = s.world.profile
        self.edges = [(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x0==x and z>z0]
        self.audit = SupportAudit(s.p,self.edges,1<<30)
        self.record = s.sensors.record
        s.sensors.record = self
        self.x = []
        self.prev = s.p.d.geom_xpos[s.p.w,0].copy()
        self.cross = np.zeros((4,4),bool)

    def __call__(self,p,act):
        self.record(p,act)
        if p.d.qpos[0]>self.edges[0][0]-.70:
            self.audit.record(p,act)

    def support(self):
        return float(sum(map(sum,self.audit.upward.values())))

    def active(self):
        return sum(int(None not in t.cross_ms and min(t.peak_command_air)>=20)
                   for t in self.audit.stairs)

    def stop(self,s,i):
        p = s.p
        x,y = p.d.qpos[:2]
        self.x.append(float(x))
        now = p.d.geom_xpos[p.w]
        for j,(edge,_) in enumerate(self.edges):
            self.cross[j] |= (self.prev<edge) & (edge<=now[:,0])
        self.prev = now[:,0].copy()
        if s.terminal and s.terminal!='finish':
            return s.terminal
        if x < -2.4 or abs(y)>s.width/2-.32:
            return 'boundary'
        if x>=SPEC['goal']:
            cleared = (self.cross.all() and (now[:,0]-p.m.geom_size[p.w,0]).min()>=self.edges[-1][0]
                       and now[:,2].min()>self.edges[-1][1])
            return 'finish' if cleared else 'incomplete'
        if s.terminal:
            return 'early_finish'
        if i>=125 and x-self.x[-126]<.04:
            return 'stall'
        if i==SPEC['ticks']-1:
            return 'timeout'
        return None


def initial(c):
    s = Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip = Probe()
    Meter(s)
    return s


def branch(c,tick,surface,action,*,start_session=initial,extra=None):
    # Replay the prefix from rest so the model, contacts, and filtered
    # sensor states all refer to the same live simulator.
    s = start_session(c)
    p = s.p
    m = s.sensors.record
    for j in range(tick):
        advance(s,c,j,surface)
        if m.stop(s,j):
            raise ValueError('Prefix terminated before decision')
    s.grip.force = action
    additional = extra(m) if extra else None
    trace, measures = [], []
    start, edge = float(p.d.qpos[0]),m.support()
    for i in range(tick,SPEC['ticks']):
        cmd = advance(s,c,i,surface)
        if i==tick:
            if s.grip.seen is None:
                raise ValueError('No recovery decision')
            first = s.grip.applied_phase.copy()
        trace.append((p.pitch(),float(p.d.qvel[4]),float(p.d.qvel[0]),cmd))
        state = m.stop(s,i)
        if len(trace) in TICKS or state:
            tilt,omega,v,command = np.array(trace).T
            dx = float(p.d.qpos[0])-start
            row = dict(ticks=len(trace),state=state,peak=float(abs(tilt).max()),
                       tilt=float(np.sqrt(np.mean(tilt**2))),rate=float(np.sqrt(np.mean(omega**2))),
                       rmse=float(np.sqrt(np.mean((v-command)**2))),distance=dx,
                       debt=float(command.sum()*DT-dx),reverse=float(np.maximum(-v,0).sum()*DT),
                       edge=m.support()-edge,active=m.active())
            if additional:
                row.update(additional())
            measures.append(row)
            if state:
                # Absorbing terminal, never simulate motion after a fall or pad
                # an early finish with fictitious velocity samples.
                while len(measures)<3:
                    measures.append(row)
                break
    return s.grip.seen,first,measures


def choose_indices(c,n):
    if not n:
        return []
    if c['name'] in FOCUS:
        return list(range(n))
    rng = np.random.default_rng(SEED+sum((i+1)*ord(k) for i,k in enumerate(c['name'])))
    count = 1 if c['batch'] in ('extra','blind') else 2
    return sorted(rng.choice(n,min(n,count),replace=False).tolist())


def collect(c,*,start_session=initial,schedule=choose_indices,extra=None):
    s = start_session(c)
    surface = road(c['domain'])
    meter = s.sensors.record
    candidates = []
    for i in range(SPEC['ticks']):
        support = meter.support()
        advance(s,c,i,surface)
        if s.grip.decision is not None:
            candidates.append((support,i,s.grip.decision,(int(s.grip.mix[0]),s.grip.mode)))
        state = meter.stop(s,i)
        if state:
            break
    rows = []
    for idx in schedule(c,len(candidates)):
        support,tick,obs,original = candidates[idx]
        arms = [branch(c,tick,surface,a,start_session=start_session,extra=extra) for a in ARMS]
        for (pose,k),(features,u,_) in zip(ARMS,arms,strict=True):
            if (obs!=features or not np.array_equal(u[POSE],arms[4*pose][1][POSE])
                    or not np.array_equal(u[DRIVE],arms[k][1][DRIVE])):
                raise ValueError('Mismatched first action')
        end = arms[ARMS.index(original)][2][-1]
        if (end['state']!=state or end['active']!=meter.active() or tick+end['ticks']!=i+1
                or abs(end['edge']+support-meter.support())>1.e-8):
            raise ValueError('Control branch did not reproduce the original trajectory')
        rows.append(dict(tick=tick,obs=obs,previous=ARMS.index(original),arms=[r[2] for r in arms]))
    return dict(case=c,rows=rows,state=state,active=meter.active(),edge=meter.support(),ticks=i+1)


def batch(work,splits,workers):
    work.mkdir(exist_ok=True,parents=True)
    archive = historical()
    sig = prior_signatures()
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            trials = []
            jobs = list(cases(split))
            for r in pool.map(collect,jobs):
                name = r['case']['name']
                if name in archive:
                    ref = archive[name]['current']
                    if (r['state']!=ref['state'] or r['active']!=ref['active_steps']
                            or abs(r['edge']-ref['upward_Ns'])>1.e-8):
                        raise ValueError('Mismatch with archive '+name)
                trials.append(r)
                if name in FOCUS:
                    save(work/(name+'.json'),r)
                if len(trials)%8==0 or len(trials)==len(jobs) or name in FOCUS:
                    print(split,len(trials),sum(len(t['rows']) for t in trials),flush=True)
            if sig!=prior_signatures():
                raise ValueError('Policy changed')
            save(work/(split+'.json'),dict(weights=sig,trials=trials))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('splits',nargs='+',choices=['history','near','extra','blind','probe'])
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    batch(args.work,args.splits,args.workers)
