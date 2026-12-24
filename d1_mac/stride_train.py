"""Train a bounded command-change residual from paired MuJoCo returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .mixed_eval import write_csv
from .stride_audit import run, speed_changes
from .stride_policy import HIGH, INIT, LOW, STD, save

SEED = 7448131
SPLIT, CROSS = 'quad_split', 'quad_cross'


def task(name, seed, start=.68, shift=0., span=.16):
    other = start-span if start>.6 else start+span
    sched = tuple((round(t+shift, 3), round(other, 4) if i%2==0 else start)
                  for i, (t, _) in enumerate(speed_changes(.68)))
    return name, seed, start, sched


def training_cases(i):
    return [task(SPLIT, 48131),
            task(SPLIT, 48131, .68, (-.18,.14,-.08,.08,.24)[i]),
            task(SPLIT, (43202,48130,44111,46103,48131)[i], .52),
            task(SPLIT, 49101+i, (.65,.55,.69,.51,.67)[i], -.12+.06*i, .14),
            task(CROSS, (43202,48108,48131,48130,43202)[i], (.68,.68,.52,.68,.52)[i])]


def selection_cases():
    return [task(n, k, v) for k in (48131, 43202, 48130) for n in (SPLIT, CROSS)
            for v in (.68, .52)] + [task(SPLIT, 48131, .68, shift) for shift in (-.22,-.04,.06,.2)]


def trial(args):
    (name, seed, start, switches), weights = args
    loads = []
    def capture(s):
        f = s.quad.force
        loads.append((f[0]+f[1], f[2]+f[3]))
    r = run(name, seed, start, switches=switches, weights=weights, callback=capture, detail=False)
    f = np.array(loads[1:])
    r['unloaded'] = float((f.min(axis=1) < 20.).mean())
    r['load_jump'] = float(np.abs(np.diff(f[:, 0]/np.maximum(1., f.sum(axis=1)))).mean())
    r['rear_early'] = sum(e['early'] and e['leg']>=2 for e in r.pop('events'))
    r['front_early'] = r['early'] - r['rear_early']
    r['reward'] = (1400*r['passed'] + 500*r['stable'] + 120*min(1., r['x']/r['goal'])
                   + (540*r['front_early']+480*r['rear_early']+210*r['lifted'])/r['targets']
                   - 420*r['unloaded'] - 245*r['load_jump'] - 680*r['speed_rmse']
                   - 5*r['pitch_deg'] - 5*r['yaw_deg'] - 160*r['max_y_m'])
    for key in ('layout','slide_mm','peak_flex'):
        del r[key]
    r['switches'] = json.dumps(r['switches'], separators=(',', ':'))
    return r


def score(pool, cases, pop, gen, log, validate=False):
    rows = list(pool.map(trial, [(c, w) for c in cases for w in pop]))
    for i, row in enumerate(rows):
        log.append(dict(generation=gen, member=i%len(pop), **row))
    table = []
    for j in range(len(pop)):
        batch = rows[j::len(pop)]
        returns = [r['reward'] for r in batch]
        total = {k:sum(r[k] for r in batch) for k in
                 ('stable','passed','targets','lifted','front_early','rear_early','early')}
        table.append(dict(member=j, anchor=batch[0]['stable'],
                          retained=sum(r['stable'] for r in batch[:12]),
                          rear=sum(r['rear_early'] for r in batch[:12]),
                          pre=sum(r['early'] for r in batch[:12]),
                          score=float(.78*np.mean(returns)+.22*min(returns)), **total))
    def priority(r):
        if validate:
            # Match the released Relay counts over the same twelve schedules.
            return (r['anchor'], r['retained'], r['rear']>=82, r['pre']>=145, r['stable'], r['score'])
        return r['anchor'], r['stable'], r['score']
    return sorted(table, key=priority, reverse=True)


def train(out, jobs):
    out.mkdir(exist_ok=False, parents=True)
    t0 = perf_counter()
    mu, sigma = INIT.copy(), STD.copy()
    rng = np.random.default_rng(SEED)
    options, history, train_rows, validation = [INIT], [], [], []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i in range(5):
            z = rng.normal(size=(5, len(mu)))
            carry = options[-2] if i else np.zeros_like(mu)
            pop = np.clip(np.vstack((mu, carry, mu+sigma*np.vstack((z, -z)))), LOW, HIGH)
            table = score(pool, training_cases(i), pop, i, train_rows)
            best = pop[[r['member'] for r in table[:3]]]
            mu = .15*mu + .85*best.mean(axis=0)
            sigma = np.maximum(.18*STD, .48*sigma+.52*best.std(axis=0))
            history.append(pop)
            options.extend([best[0].copy(), mu.copy()])
            write_csv(out/'train.csv', train_rows)
            np.savez(out/'search.npz', weights=history, options=options)
            print(i, table[0], round(perf_counter()-t0, 2), flush=True)
        table = score(pool, selection_cases(), options, len(history), validation, validate=True)
        write_csv(out/'validation.csv', validation)
    save(out/'policy.json', options[table[0]['member']])
    report = dict(seed=SEED, jobs=jobs, train=len(train_rows), selection=len(validation),
                  candidates=table, chosen=table[0], elapsed_s=perf_counter()-t0)
    (out/'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('selected', table[0], report['elapsed_s'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, choices=range(1, 9), default=5)
    args = p.parse_args()
    train(args.out, args.jobs)
