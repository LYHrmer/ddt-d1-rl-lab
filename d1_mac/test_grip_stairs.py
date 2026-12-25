"""Paired 8 cm stair evaluation. The two previously published falls are training points."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import unittest

import numpy as np

from .grip_policy import ROOT, Grip, load
from .grip_train import HARD, run, samples
from .test_p0_regression import stress_trial
from .support_terrain import scenarios


def cases():
    yield 'historical', [(d,.6) for d in HARD]
    yield 'anchor', [({},.6),(dict(mass=.95,inertia=.98,damping=1.09,mu=1.08,delay=1),.6),
                     (dict(mass=1.06,inertia=1.09,damping=.90,mu=.83,delay=1),.6)]
    rng = np.random.default_rng(309812)
    yield 'heldout_fixed', [(d,.6) for d in samples(rng,40)]
    yield 'heldout_speed', [(d,rng.uniform(.56,.66)) for d in samples(rng,40)]


def evaluate(workers,trace):
    weights = load()
    report = {}
    with ProcessPoolExecutor(workers) as pool:
        for label,group in cases():
            jobs = [(d,cmd,w,False) for d,cmd in group for w in (None,weights)]
            results = list(pool.map(run,jobs))
            rows = []
            for (d,cmd),old,new in zip(group,results[::2],results[1::2]):
                rows.append(dict(domain=d,command=cmd,old=old,new=new))
            if label=='historical':
                assert all(r['old']['state']=='fallen' and r['new']['passed'] for r in rows)
                if trace:
                    trace.mkdir(parents=True,exist_ok=True)
                    for variant,w in [('old',None),('new',weights)]:
                        with (trace/(variant+'.json')).open('w') as stream:
                            for r in rows:
                                replay = run((r['domain'],r['command'],w,False),stream)
                                for key,value in replay.items():
                                    target = r[variant][key]
                                    if key in ("batteryJ","peakW","peak100W"):
                                        np.testing.assert_allclose(value,target,rtol=1e-11)
                                    else:
                                        assert value==target
            if label=='anchor':
                for r in rows:
                    assert r['new']['passed'] and not r['new']['active_ticks']
                    assert r['new']['peak_pitch_deg']==r['old']['peak_pitch_deg']
            summary = {}
            for v in ['old','new']:
                scores = [r[v] for r in rows]
                summary[v] = dict(passed=sum(r['passed'] for r in scores),falls=sum(r['state']=='fallen' for r in scores),
                                  total=len(group),max_pitch_deg=max(r['peak_pitch_deg'] for r in scores),
                                  active=sum(bool(r['active_ticks']) for r in scores))
            summary['regressions'] = sum(r['old']['passed'] and not r['new']['passed'] for r in rows)
            print(label,summary,flush=True)
            report[label] = dict(summary=summary,rows=rows)
    (ROOT/'evaluation.json').write_text(json.dumps(dict(heldout_seed=309812,results=report),indent=2)+'\n')


class GripTests(unittest.TestCase):
    def test_stress(self):
        spec = next(s for s in scenarios() if s['name']=='stairs_80')
        for d in HARD:
            with self.subTest(domain=d):
                actual = stress_trial(spec,d)
                self.assertTrue(actual['passed'])
                self.assertEqual(actual['wheel_edge_crossings'],16)
                self.assertLess(actual['peak_pitch_deg'],25)

    def test_launch_and_camera_gate(self):
        actor = Grip()
        delta = np.array([.25,-.4,5.,-.25,.4,-5.])
        body = np.array([.6,.6,0.,-1.,0.])
        edge = [(.1,.08)]
        for _ in range(16):
            self.assertIs(actor.step(body,.6,edge,delta),delta)
        # Wheel spin after launch may be due to lifting. It must not arm the residual.
        self.assertIs(actor.step(body,.3,edge,delta),delta)
        actor.step(np.zeros_like(body),0.,edge,delta)
        self.assertIs(actor.step(body,.3,[],delta),delta)
        self.assertIs(actor.step(body,.3,[(.1,.07)],delta),delta)
        adjusted = actor.step(body,.3,edge,delta)
        self.assertFalse(np.array_equal(adjusted,delta))
        self.assertTrue((abs(adjusted)<=[.25,.4,5.]*2).all())
        actor.step(np.zeros_like(body),0.,edge,delta)
        self.assertIs(actor.step(body,.6,edge,delta),delta)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--trace',type=Path)
    args = parser.parse_args()
    evaluate(args.workers,args.trace)
    unittest.main(argv=[__file__])
