"""Measure a command ramp inside the flight of stairs on unseen native domains.

For an unbiased edge comparison require both controllers to finish, and report
the subset of risers that were lifted actively by both on the same episode.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .grip_adaptive import Adaptive
from .grip_train import run, samples

SEED = 463710
HERE = Path(__file__).parent / 'results'


def commands():
    # Revisit the two wide-speed sets, including all fifteen former failures.
    data = json.loads((HERE / 'grip_adaptive/evaluation.json').read_text())
    extra = json.loads((HERE / 'stair_adaptive/confirmation.json').read_text())
    for r in [r for r in data['held'] if r['group'] == 'wide'] + extra['cases']:
        yield dict(group='archive', index=r['index'], domain=r['domain'], start=r['command'])
    # Each pair below uses identical dynamics and final commanded speed.
    rng = np.random.default_rng(SEED)
    for i, d in enumerate(samples(rng, 48)):
        start, end = rng.uniform(.62, .80), rng.uniform(.45, .59)
        onset = rng.uniform(1.65, 2.50) / start
        duration = rng.uniform(.55, 1.50)
        yield dict(group='steady', index=i, domain=d, start=end)
        yield dict(group='brake', index=i, domain=d, start=start, end=end,
                   onset_s=onset, duration_s=duration)


def evaluate(task):
    case, version = task
    cls = Adaptive
    if version == 'wide':
        from .grip_brake import Transfer
        cls = Transfer
    elif version == 'no_brake':
        from .grip_wide import Wide
        cls = Wide
    speed = case['start']

    def ramp(t):
        u = min(1., max(0., (t - case['onset_s']) / case['duration_s']))
        return speed + (case['end'] - speed) * u

    return run((case['domain'], speed, True, False), controller=lambda _: cls(),
               schedule=ramp if 'end' in case else None, audit=True, stage_detail=True)


def summarize(rows):
    paired = [r for r in rows if r['adaptive']['passed'] and r['wide']['passed']]
    result = dict(n=len(rows), matched=len(paired),
                  rescued=[r['index'] for r in rows if not r['adaptive']['passed'] and r['wide']['passed']],
                  lost=[r['index'] for r in rows if r['adaptive']['passed'] and not r['wide']['passed']])
    common = [(r, j) for r in paired for j in range(4)
              if all(r[k]['stages'][j]['active'] for k in ('adaptive', 'wide'))]
    result['shared_active'] = len(common)
    for k in ('adaptive', 'wide'):
        runs = [r[k] for r in paired]
        active = [s for v in runs for s in v['stages'] if s['active']]
        impulses = [r[k]['stages'][j]['upward_Ns'] for r, j in common]
        for v in runs:
            assert v['active_steps'] == sum(s['active'] for s in v['stages'])
            assert abs(v['upward_Ns'] - sum(s['upward_Ns'] for s in v['stages'])) < 1e-6
        result[k] = dict(passed=sum(r[k]['passed'] for r in rows),
                         four_active_pass=sum(r[k]['passed'] and r[k]['active_steps']==4 for r in rows),
                         matched_active=len(active),
                         active_Ns=mean(s['upward_Ns'] for s in active) if active else None,
                         shared_active_Ns=mean(impulses) if impulses else None,
                         **{field:mean(r[field] for r in runs) if runs else None
                            for field in ('upward_Ns','front_Ns','speed_rmse_mps','peak_pitch_deg')})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--save-baseline', type=Path)
    p.add_argument('--use-baseline', type=Path)
    p.add_argument('--ablate', type=Path, help='Compare against Wide alone using a completed transfer.json')
    args = p.parse_args()
    cases = list(commands())
    assert len(cases) == 224
    if args.ablate:
        if args.ablate.resolve() == args.out.resolve():
            p.error('Use a separate output for ablation')
        trials = json.loads(args.ablate.read_text())['rows']
        decel = [c for c in cases if c['group']=='brake']
        paired = [r for r in trials if r['group']=='brake']
        with ProcessPoolExecutor(args.workers) as pool:
            disabled = pool.map(evaluate, ((c,'no_brake') for c in decel))
            for c, row, result in zip(decel, paired, disabled, strict=True):
                if any(row[k]!=v for k,v in c.items()):
                    raise ValueError('Mismatched braking inputs')
                row['no_brake'] = result
        stats = summarize([dict(row,adaptive=row['no_brake']) for row in paired])
        stats['no_brake'] = stats.pop('adaptive')
        args.out.write_text(json.dumps(dict(seed=SEED, stats=stats, rows=paired), allow_nan=False)+'\n')
        print(json.dumps(stats, indent=2))
        return
    rows = [c.copy() for c in cases]
    if args.use_baseline:
        cached = json.loads(args.use_baseline.read_text())
        if cached['cases'] != cases:
            raise ValueError('Mismatched domains or commands')
        for row, prev in zip(rows, cached['previous'], strict=True):
            row['adaptive'] = prev
    with ProcessPoolExecutor(args.workers) as pool:
        for k in ('adaptive', 'wide'):
            if k in rows[0]:
                continue
            for row, r in zip(rows, pool.map(evaluate, ((c,k) for c in cases)), strict=True):
                row[k] = r
            if k == 'adaptive' and args.save_baseline:
                args.save_baseline.write_text(json.dumps(dict(cases=cases, previous=[r[k] for r in rows])))
                return
    groups = {g:summarize([r for r in rows if r['group']==g]) for g in ('archive','brake','steady')}
    if groups['archive']['adaptive']['passed'] != 113:
        raise ValueError('Expected 113/128 archived passages')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(seed=SEED, reference='09c27a4', groups=groups, rows=rows),
                                   separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main()
