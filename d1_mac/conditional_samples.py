"""From-rest sampling and matched eight-way interventions on a single simulator snapshot."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from .conditional_actions import Probe, ARMS, PREVIOUS
from .effect_cases import KEYS
from .grip_split_value import DRIVE, POSE, PERIOD
from .select_phase import save
from .split_audit import SupportAudit
from .split_value_samples import (advance, branch, HORIZON, SPEC, Session, apply_domain,
                                  fresh, road)

SEED = 613540
# Each group has one fixed-grip and one changing-grip seed.
SPLITS = dict(extra=(SEED, 48), validation=(SEED+2, 40), blind=(SEED+4, 96))


def cases(split):
    if split in SPLITS:
        seed, n = SPLITS[split]
        for c in fresh(seed, n=n):
            prefix = 'V' if c['group']=='moving' else 'L'
            yield dict(c, name=f'{split}-{prefix}{c["index"]}', batch=split)
        return
    data = json.loads((PREVIOUS/'confirmation.json').read_text())
    old = {r['name']: {k:r[k] for k in (*KEYS,'name')} for r in data['rows']}
    if split == 'archive':
        yield old.pop('CV64')
        yield from old.values()
        return
    if split != 'near':
        raise ValueError(split)
    examples = json.loads((PREVIOUS/'examples.json').read_text())['rows']
    # Focus on terminal splits and reversals in the drive advantage. Include
    # the original model's failures even if no one decision explained them.
    parents = ['CV64'] + [r['name'] for r in examples if r['source']=='confirmation'
                 and (r['terminal'] or abs(r['interaction'][1]) > 2*abs(r['delta'][1]))]
    parents += [r['name'] for r in data['rows'] if not r['balanced']['passed']]
    rng = np.random.default_rng(SEED+10)
    for name in dict.fromkeys(parents):
        c = old[name]
        for i in range(24 if name=='CV64' else 3):
            d = c['domain'].copy()
            d['mu'] += rng.uniform(-.015,.015)
            if 'low' in d:
                d['low'] += rng.uniform(-.009,.009)
                d['offset'] += rng.uniform(-.016,.016)
            scale = rng.uniform(.98,1.02)
            d['mass'] *= scale
            d['inertia'] *= scale
            yield dict(c, name=f'near-{name}-{i}', parent=name, domain=d,
                start=c['start']+rng.uniform(-.008,.008), end=c['end']+rng.uniform(-.008,.008),
                onset_s=c['onset_s']+rng.uniform(-.04,.04), duration_s=c['duration_s']+rng.uniform(-.04,.04))


def monitor(s):
    profile = s.world.profile
    edges = [(x,z) for (x0,z0),(x,z) in zip(profile,profile[1:]) if x0==x and z>z0]
    audit = SupportAudit(s.p, edges, 1<<30)
    record = s.sensors.record
    def watch(plant, action):
        record(plant, action)
        audit.record(plant, action)
    s.sensors.record = watch
    def done():
        s.sensors.record = record
        return dict(edge=float(sum(map(sum,audit.upward.values()))))
    return done


def intervene(s,c,i,surface):
    trials = []
    for arm in ARMS:
        result = branch(s,c,i,surface,arm,observe=monitor)
        if result is None:
            if trials:
                raise ValueError('Unmatched decision')
            return None
        trials.append(result)
    obs, action, _ = trials[0]
    for (p,k),(x,u,_) in zip(ARMS,trials,strict=True):
        if (x!=obs or not np.array_equal(u[DRIVE],trials[k][1][DRIVE])
                or not np.array_equal(u[POSE],trials[4*p][1][POSE])):
            raise ValueError('Observation or actuator mismatch')
    if not all(m['ticks']==HORIZON or m['failed'] for _,_,m in trials):
        return None
    return dict(tick=i,obs=obs,arms=[m for _,_,m in trials],first=action.tolist())


def collect(c):
    s = Session('stairs_80')
    apply_domain(s.p,c['domain'])
    s.grip = Probe()
    surface = road(c['domain'])
    rows, states = [], []
    for i in range(SPEC['ticks']):
        age = s.grip.settle_age
        r = None
        if age>0 and (age-1)%PERIOD==0 and i+HORIZON<=SPEC['ticks']:
            r = intervene(s,c,i,surface)
        advance(s,c,i,surface)
        if r:
            if r['obs']!=s.grip.decision or not np.array_equal(s.grip.applied_phase,r.pop('first')):
                raise ValueError('Live and copied simulator differ')
            rows.append(r)
        states.append(float(s.p.d.qpos[0]))
        if s.terminal or states[-1]>=SPEC['goal'] or (i>=125 and states[-1]-states[-126]<.04):
            break
    return dict(case=c,rows=rows)


def batch(work,splits,workers):
    work.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            records = []
            jobs = list(cases(split))
            for t in pool.map(collect,jobs):
                records.append(t)
                if len(records)%24==0 or len(records)==len(jobs):
                    print(split,len(records),sum(len(t['rows']) for t in records),flush=True)
                if t['case']['name']=='CV64':
                    case = next(r for r in t['rows'] if r['tick']==239)
                    save(work/'cv64.json',case)
                    print('CV64',[(m['ticks'],m['failed']) for m in case['arms']],flush=True)
            save(work/(split+'.json'),records)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('splits',nargs='+',choices=['archive','near',*SPLITS])
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    batch(args.work,args.splits,args.workers)
