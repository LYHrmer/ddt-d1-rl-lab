"""Cross-entropy search over command history, axle support and landing time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .mixed_eval import write_csv
from .stride_audit import schedules as previous
from .stride_train import task, SPLIT, CROSS
from .tempo_audit import run, changes, CLOCK, speed_changes
from .tempo_policy import HIGH, INIT, LOW, STD, save

SEED = 7315023
ANCHORS = [(CROSS,50123,.67,changes()),(SPLIT,48131,.68,speed_changes(.68))]


def training_cases(i):
    # Vary one change relative to the preceding changes, not just the start time.
    times = list(CLOCK)
    times[2] += (-.18,.14,-.08,.26)[i]
    return [*ANCHORS, (CROSS,50123,.67,changes(times=times)),
            task(SPLIT,48131, .68, shift=(-.22,.06,-.04,.2)[i]),
            (SPLIT if i%2 else CROSS, (50121,50124,50122,50123)[i], .54, changes(.54,.67))]


def validation_cases():
    groups = dict(previous())
    return groups['switches'] + groups['mixed_speed'] + [
        task(SPLIT,48131,.68,shift=t) for t in (-.22,-.04,.06,.2)]


def trial(args):
    (name,seed,speed,switches), weights = args
    loads = []
    def observe(s):
        f = s.quad.force
        loads.append((f[0]+f[1],f[2]+f[3]))
    r = run(name,seed,speed,switches=switches,weights=weights,callback=observe,detail=False)
    f = np.array(loads[1:])
    r['unloaded'] = float((f.min(axis=1)<20.).mean())
    r['load_jump'] = float(np.abs(np.diff(f[:,0]/np.maximum(1.,f.sum(axis=1)))).mean())
    r['rear'] = sum(e['early'] and e['leg']>=2 for e in r.pop('events'))
    r['reward'] = (1550*r['passed'] + 500*r['stable'] + 130*min(1., r['x']/r['goal'])
                   + (410*r['early']+740*r['rear']+225*r['lifted'])/r['targets']
                   - 320*r['unloaded'] - 245*r['load_jump'] - 550*r['speed_rmse']
                   - 5*r['pitch_deg'] - 7*r['yaw_deg'] - 220*r['max_y_m'])
    for key in ('layout','slide_mm','peak_flex'):
        del r[key]
    r['switches'] = json.dumps(r['switches'],separators=(',',':'))
    return r


def score(pool,cases,pop,gen,log,validate=False):
    rows = list(pool.map(trial, [(c,w) for c in cases for w in pop]))
    for i,row in enumerate(rows):
        log.append(dict(generation=gen,member=i%len(pop),**row))
    table = []
    for j in range(len(pop)):
        batch = rows[j::len(pop)]
        returns = [r['reward'] for r in batch]
        anchors = sum(r['stable'] for r,c in zip(batch,cases,strict=True) if c in ANCHORS)
        entry = dict(member=j, anchors=anchors, score=float(.7*np.mean(returns)+.3*min(returns)),
                     **{k:sum(r[k] for r in batch) for k in ('stable','passed','early','rear','targets','lifted')})
        if validate:
            entry['standard'] = [sum(r['stable'] for r in batch[:28]),sum(r['early'] for r in batch[:28]),
                                 sum(r['rear'] for r in batch[:28])]
            entry['rear_by_set'] = [sum(r['rear'] for r in section) for section in (batch[:12],batch[12:28])]
        table.append(entry)
    def priority(r):
        if validate:
            stable,early,rear = r['standard']
            return (r['anchors'],stable,early>=345,rear>=189,r['stable'],rear,early,r['score'])
        return (r['anchors'],r['stable'],r['score'])
    return sorted(table,key=priority,reverse=True)


def train(out,jobs):
    out.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    train_rows,validation,history,options = [],[],[],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        probe = np.random.default_rng(109).normal(size=(8,len(INIT)))
        pop = np.clip(np.vstack((np.zeros_like(INIT),INIT,INIT+probe*STD)),LOW,HIGH)
        first = score(pool,ANCHORS,pop,0,train_rows)
        elite = pop[[r['member'] for r in first[:2]]]
        options.extend(elite)
        history.append(pop)
        mu, sigma = elite.mean(axis=0), STD*.68
        for i in range(4):
            z = rng.normal(size=(4,len(mu)))
            pop = np.clip(np.vstack((mu,elite[0],mu+sigma*np.vstack((z,-z)))),LOW,HIGH)
            table = score(pool,training_cases(i),pop,i+1,train_rows)
            elite = pop[[r['member'] for r in table[:3]]]
            mu = .2*mu + .8*elite.mean(axis=0)
            sigma = np.maximum(.18*STD,.55*sigma+.45*elite.std(axis=0))
            history.append(pop)
            for w in [*elite,mu]:
                if not any(np.array_equal(o,w) for o in options):
                    options.append(w)
                    break
            if i%2 and not np.array_equal(options[-1],mu):
                options.append(mu.copy())
            write_csv(out/'train.csv',train_rows)
            np.savez(out/'search.npz',weights=history,options=options)
            print(i,table[0],len(options),round(perf_counter()-start,1),flush=True)
        table = score(pool,validation_cases(),options,5,validation,validate=True)
        write_csv(out/'validation.csv',validation)
    save(out/'policy.json',options[table[0]['member']])
    report = dict(seed=SEED, jobs=jobs, train=len(train_rows),selection=len(validation),
                  candidates=table,chosen=table[0],elapsed_s=perf_counter()-start)
    (out/'fit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('selected',table[0],report['elapsed_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=6)
    args=p.parse_args()
    train(args.out,args.jobs)
