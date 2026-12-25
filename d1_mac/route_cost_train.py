"""Offline Monte Carlo control with whole-route actions and vector returns.

Each reset is an independent contextual bandit episode. The frozen navigator,
including camera veto and emergency replans, is part of the environment.
Only training returns participate in policy selection.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def signature(r):
    p = r['route']
    return (r['dt'], p['option'], tuple(v for leg in p['legs'] for v in leg)
            + tuple(p['heights']) + tuple(p['margins']))


def tail_index(arm):
    return 0 if arm == 'ground' else 4*len(arm.split('+'))


def returns(r):
    return np.array([-r['seconds'], -r['joules'], float(r['completed']),
                     -r['landing']['tiltDeg'], -r['landing']['settleS']])


def prefix(k):
    # Camera vetoes depend on the approach and landing bay. A waypoint
    # beyond that bay must not predict whether it is temporarily occupied.
    dt, arm, x = k
    i = tail_index(arm)
    return (dt, arm, x[:i]+x[i+4:] if i else x)


def collect(rows):
    prefixes = defaultdict(list)
    # Sample-average MC updates conditional on executing the plan.
    # A vetoed crossing returns a success reward of zero, but the recovery
    # detour is a different action with a different duration and work.
    q, visits = {}, defaultdict(int)
    for r in rows:
        k = signature(r)
        prefixes[prefix(k)].append(float(r['completed']))
        if not r['completed']:
            continue
        visits[k] += 1
        value = q.setdefault(k, np.zeros(5))
        value += (returns(r) - value) / visits[k]
    for k, v in q.items():
        v[2] = np.mean(prefixes[prefix(k)])
    return q, prefixes


def fit(rows):
    q, prefixes = collect(rows)
    groups = defaultdict(list)
    for (dt, arm, x), values in sorted(q.items()):
        groups[(dt, arm)].append([x, values.tolist()])
    # Share a fitted cruise residual across actions. Estimate from observed
    # changes in straight tails with identical prefixes, excluding vetoes.
    slopes = []
    for (_, arm), samples in groups.items():
        if not arm.endswith('jump'):
            continue
        i = tail_index(arm)
        for x, a in samples:
            for y, b in samples:
                if x[:i] != y[:i] or x[i+1:] != y[i+1:] or x[i+1] != 0:
                    continue
                if y[i] > x[i]:
                    slopes.append((np.array(a[:2])-b[:2])/(y[i]-x[i]))
    cruise = np.median(slopes, axis=0)
    assert np.all(cruise > 0)
    # Nonparametric Q approximation. Select neighbourhood size by policy
    # improvement on held-out *training* contexts, not scalar regression loss.
    heads = {}
    choices = [1, 2, 3, 4, 6, 8]
    contexts = defaultdict(list)
    for r in rows:
        contexts[(r['map'], r['dt'], r['x'], r['y'])].append(r)
    validation = {}
    for (dt, arm), samples in sorted(groups.items()):
        x = np.array([s[0] for s in samples])
        v = np.array([s[1] for s in samples])
        span = np.ptp(x, axis=0)
        span[span < 1e-5] = 1
        approaches = [[point, float(np.mean(outcomes))]
                      for (t, a, point), outcomes in sorted(prefixes.items())
                      if (t, a) == (dt, arm) and arm != 'ground']
        heads[f'{dt}/{arm}'] = dict(span=span.tolist(), samples=samples, approaches=approaches)
        for i, point in enumerate(x):
            # Withhold duplicate geometry shared by several maps together.
            d = np.linalg.norm((x-point)/span, axis=1)
            ids = np.argsort(d, kind='stable')[1:]
            length = x[ids, :tail_index(arm)+4:4]
            delta = length.sum(axis=1)-point[:4*length.shape[1]:4].sum()
            residual = v[ids, :2] + delta[:, None]*cruise
            weights = 1/np.maximum(d[ids], 1e-9)**2
            validation[(dt, arm, tuple(point))] = np.stack([
                np.average(residual[:k], axis=0, weights=weights[:k]) for k in choices])
    regret = np.zeros((len(choices), 2))
    count = 0
    for trials in contexts.values():
        if len(trials) < 2 or not all(t['completed'] for t in trials):
            continue
        actual = np.array([returns(t)[:2] for t in trials])
        estimate = np.array([validation[signature(t)] for t in trials])
        action = estimate.argmax(axis=0)
        regret += actual.max(axis=0) - actual[action, np.arange(2)]
        count += 1
    best = [choices[i] for i in regret.argmin(axis=0)]
    jumps = [r for r in rows if r['completed'] and r['landing']['count']]
    rates = [np.mean(prefixes[prefix(signature(r))]) for r in jumps]
    # Lower tail of the successful landing envelope, not the map identifier.
    policy = dict(heads=heads, k=best, cruise=cruise.tolist(),
                  completion=float(np.quantile(rates, .25)),
                  clearance=float(np.quantile([r['route']['margins'][-1] for r in jumps], .25)),
                  tilt=max(r['landing']['tiltDeg'] for r in jumps),
                  settle=max(r['landing']['settleS'] for r in jumps))
    report = dict(episodes=len(rows), completed=sum(r['completed'] for r in rows),
                  arrivals=sum(r['success'] for r in rows), jumps=len(jumps), states=len(q),
                  folds=count, k=best, meanRegret=dict(zip(choices, (regret/count).tolist())))
    return policy, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'results/nav_cost')
    args = parser.parse_args()
    rows = [json.loads(s) for f in args.files for s in f.read_text().splitlines()]
    rows.sort(key=lambda r: (r['map'], r['dt'], r['x'], r['y'], r['choice']))
    assert all(r['choice'] == r['route']['option'] and r['engine'] == 'native'
               and r['mode'] == 'collect' for r in rows)
    assert len(rows) == len({(r['map'], r['dt'], r['x'], r['y'], r['choice']) for r in rows})
    policy, report = fit(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    def encode(x):
        return json.dumps(x, separators=(',', ':'), allow_nan=False)
    (args.out/'train.jsonl').write_text(''.join(encode(r)+'\n' for r in rows))
    (args.out/'policy.js').write_text('export const routeCostPolicy='+encode(policy)+';\n')
    (args.out/'training.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
