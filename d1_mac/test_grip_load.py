"""Paired low-grip stair tests against 3b2dbe0; new dynamics are evaluation-only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

import numpy as np

from . import grip_online as old
from .grip_load import ROOT, Predictive, features, intervention, load
from .grip_load_train import archive, road
from .grip_train import run, samples

SEED = 904183


def cases():
    known = archive()
    yield 'hard', [known.pop('speed19')]
    yield 'preserve', list(known.values())
    rng = np.random.default_rng(SEED)
    yield 'fixed', [('newFixed'+str(i), d, .60) for i, d in enumerate(samples(rng, 40))]
    yield 'speed', [('newSpeed'+str(i), d, rng.uniform(.56, .66)) for i, d in enumerate(samples(rng, 40))]
    dynamic = []
    for i, d in enumerate(samples(rng, 24)):
        low = rng.uniform(.35, .45)
        d.update(mu=rng.uniform(.70, .92), low=low, offset=rng.uniform(-.15, .15))
        dynamic.append((str(i), d, .60 if i % 2 == 0 else rng.uniform(.56, .66)))
    for mode in ('smooth', 'patch'):
        yield mode, [(mode+i, dict(d, mode=mode), cmd) for i, d, cmd in dynamic]


def evaluate(case, trace=None):
    i, d, cmd = case
    prev = run((d, cmd, old.load(), False), trace and trace[0], controller=old.Online,
               road=road(d), index=i)
    estimates, valid, loads = [], [], []

    class Probe(Predictive):
        def step(self, body, speed, edges, delta, axle, force):
            out = super().step(body, speed, edges, delta, axle, force)
            estimates.append(tuple(self.support))
            valid.append(out is not delta)
            loads.append((sum(force[:2]), sum(force[2:])))
            return out

    agent = Probe()

    def use_agent(weights):
        return agent

    now = run((d, cmd, load(), False), trace and trace[1], controller=use_agent,
              road=road(d), index=i)
    now['corrections'] = int(agent.corrections)
    active = np.array(valid[:-2], dtype=bool)
    force = np.array(loads)
    target = .5*(force[1:-1]+force[2:])[active]
    pred = np.array(estimates[:-2])[active]
    error = dict(n=int(active.sum()), forecast_N_abs_sum=float(abs(pred-target).sum()),
                 persistence_N_abs_sum=float(abs(force[:-2][active]-target).sum()))
    return dict(index=i, domain=d, command=cmd, old=prev, new=now, prediction=error)


def compare(rows):
    summary = dict(n=len(rows), interventions=sum(r['new']['corrections']>0 for r in rows),
                   regressions=sum(r['old']['passed'] and not r['new']['passed'] for r in rows))
    for name in ('old', 'new'):
        summary[name] = dict(passed=sum(r[name]['passed'] for r in rows),
                             falls=sum(r[name]['state']=='fallen' for r in rows),
                             max_pitch_deg=max(r[name]['peak_pitch_deg'] for r in rows))
    n = sum(r['prediction']['n'] for r in rows)
    summary['prediction_frames'] = n
    for name in ('forecast', 'persistence'):
        total = sum(r['prediction'][name+'_N_abs_sum'] for r in rows)
        summary[name+'_mae_N'] = total/(2*n) if n else None
    return dict(summary=summary, rows=rows)


def trace_hard(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path/'old.json').open('w') as a, (path/'new.json').open('w') as b:
        return evaluate(archive()['speed19'], (a, b))


class LoadTests(unittest.TestCase):
    def test_prediction(self):
        a, predictor = load()
        x = features([.6, 0., 0., 0., 0.], .6, [.6, .6], [100.]*4, [0.]*6, 0.)
        self.assertEqual(predictor.shape, (len(x), 2))
        self.assertEqual(a.shape, (6,))
        self.assertEqual(intervention(.6, .6, 0., [500.,0.]), 0.)
        self.assertEqual(intervention(.6, .25, -.16, [50.,300.]), 0.)
        self.assertGreater(intervention(.6, .25, -.16, [300.,50.]), .8)

    def test_reset(self):
        controller = Predictive()
        controller.boost = .9
        controller.prev_speed = .8
        controller.reset()
        self.assertEqual(controller.boost, 0.)
        self.assertIsNone(controller.prev_speed)
        self.assertEqual(controller.risk, 0.)

    def test_speed19(self):
        out = evaluate(archive()['speed19'])
        self.assertEqual(out['old']['state'], 'fallen')
        self.assertEqual(out['old']['wheel_edge_crossings'], 12)
        self.assertTrue(out['new']['passed'])
        self.assertEqual(out['new']['wheel_edge_crossings'], 16)
        self.assertGreater(out['new']['corrections'], 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--trace-only', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.trace_only and not args.trace:
        parser.error('--trace-only requires --trace')
    traced = trace_hard(args.trace) if args.trace else None
    if args.trace_only:
        print(json.dumps(traced, indent=2))
    else:
        results = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for name, group in cases():
                rows = list(pool.map(evaluate, group))
                if traced and name == 'hard':
                    for key in ('old', 'new'):
                        for metric in ('peakW', 'peak100W', 'batteryJ'):
                            np.testing.assert_allclose(rows[0][key][metric], traced[key][metric],
                                                       rtol=1e-11)
                            traced[key][metric] = rows[0][key][metric]
                    assert rows[0] == traced
                results[name] = compare(rows)
                print(name, results[name]['summary'], flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        report = dict(seed=SEED, baseline='3b2dbe0', results=results)
        (args.out/'evaluation.json').write_text(json.dumps(report, separators=(',', ':'))+'\n')
