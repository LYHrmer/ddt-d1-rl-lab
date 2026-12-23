"""Checks for joint control, reward accounting and 500 Hz contact measurements."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .clear_policy import JointLift, residual, SHAPE_W, BOUNDS
from .clear_train import BASE, align, edge_reward, outcome, save
from .clear_select import development
from .clear_audit import cases
from .d435_run import trial
from .mixed_audit import _Riser
from .random_select import scene
from .timing import TimingDriver

RESULTS = Path(__file__).parent/'results/clearance'


class JointTests(unittest.TestCase):
    def test_crossing_uses_lower_wheel_and_simultaneous_load(self):
        r = _Riser(2., .1, .05, True)
        r.update(2, 2., .104, .20, 90)
        r.update(3, 2., .098, .20, 110)
        r.update(3, 2.1, .12, .20, 112)
        for ms, mask in [(90,4),(92,8),(94,12),(96,12),(100,12),(102,4)]:
            r.support_sample(mask, ms)
        row = r.detail(1)
        self.assertAlmostEqual(row['rear_edge_mm'], -2.)
        self.assertEqual(row['rear_edge_ms'], 110)
        self.assertEqual(row['rear_support_ms'], 4)
        self.assertIsNone(row['front_edge_ms'])
        self.assertEqual(row['front_support_ms'], 0)

    def test_reward_and_attribution(self):
        step = dict(front_active=1, rear_active=1, front_support_ms=100, rear_support_ms=80,
                    rear_edge_mm=0., front_edge_mm=0., rear_pre_mm=35., rise_mm=50.,
                    rear_command_air_ms=48)
        for patch in [dict(rear_active=0), dict(rear_support_ms=0),
                      dict(rear_edge_mm=-3.), dict(rear_edge_mm=None)]:
            self.assertLess(edge_reward(step | patch), edge_reward(step))
        self.assertEqual(edge_reward(step | dict(rear_edge_mm=3.)),
                         edge_reward(step | dict(rear_edge_mm=10.)))
        row = dict(max_pitch_deg=10.,max_roll_deg=0.,steps_passed=4,park_pass=1,active_pass=1,clean=1)
        for patch in [dict(max_pitch_deg=15.),dict(max_roll_deg=7.),dict(clean=0)]:
            self.assertLess(outcome(row | patch,[step]*4), outcome(row,[step]*4))
        steps = [dict(edge_m=2.+.3*i) for i in range(4)]
        self.assertEqual(align([2.,2.3,2.61,2.88],steps), [0,1,2,3])
        self.assertIsNone(align([2.,2.3,2.31,2.9],steps))
        self.assertIsNone(align([2.,2.3,2.6,3.1],steps))

    def test_zero_residual_exactly_replays_height_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'before.npz'
            save(path,np.zeros(SHAPE_W))
            def simulate(w):
                return trial(scene(0.), w, 43, .7847431527035513, -.08015836202720727, 'test')[:2]
            self.assertEqual(simulate(path), simulate(BASE))

    def test_decide_once_and_bound_both_actions(self):
        calls = []
        def decision(x, d):
            calls.append(x)
            return np.array([.8,-.5,1.,-1.])
        lift = JointLift(lambda x: np.ones(6),lambda x:np.zeros(2),decision)
        body = np.array([.78,.74,.04,0.,0.,0.,0.,0.])
        self.assertFalse(lift.step(body,.2,[]).any())
        for d in [.6,.59,.58]:
            lift.step(body,.2,[(d,.05)])
        self.assertEqual(len(calls), 1)
        raw = np.array([.8,-.5,1.,-1.])
        change = residual(calls[0],raw)
        self.assertTrue((np.abs(change) <= BOUNDS).all())
        np.testing.assert_allclose(lift.plans[0][2],.16+.08*np.tanh(change[:2]))
        np.testing.assert_allclose(lift.plans[0][3],1.+change[2:])
        lift.step(np.zeros(8),.2,[])
        self.assertFalse(lift.plans)

    def test_paired_sampling_is_separate_from_fresh_test(self):
        with (RESULTS/'sampled.csv').open() as f:
            samples = list(csv.DictReader(f))
        seen = {(v,2.+o-x) for _,v,o,_,x in development()}
        seen.update((v,2.+o-x) for _,(_,v,o,_,x) in cases('history'))
        for a,b in zip(samples[::2], samples[1::2]):
            for k in ('update','speed','distance_m','seed','key','hard_source'):
                self.assertEqual(a[k],b[k])
            self.assertEqual([int(a['sign']),int(b['sign'])],[1,-1])
            seen.add((float(a['speed']),float(a['distance_m'])))
        fresh = {(v,2.+o-x) for _,(_,v,o,_,x) in cases()}
        self.assertEqual(len(fresh),600)
        self.assertTrue(seen.isdisjoint(fresh))


if __name__ == '__main__':
    unittest.main()
