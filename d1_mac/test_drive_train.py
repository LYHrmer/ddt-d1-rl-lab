"""Check the same trajectory is observed in branch training and full rollouts."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from .advance_audit import measure
from .balance_diagnose import grid
from .drive_train import BASELINE, DriveAudit, initial, motion, paired, read, save, score
from .pace_run import run_episode


class DriveTests(unittest.TestCase):
    def test_reproduction_and_branch(self):
        _, seed, v, x = next(grid())
        w = initial()
        noise = np.random.default_rng(261402).normal(0.,.003,w.shape)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'pilot.npz'
            for cmd,band in ((.493,'low'),(v,'focus')):
                for branch in paired(((cmd,x,seed,0),band,w,noise)):
                    save(path,w+branch['sign']*noise)
                    row,steps,_ = run_episode(path,seed,cmd,x,audit_type=DriveAudit)
                    r = motion(row,steps,row.pop('xs'))
                    self.assertEqual(r,{k:branch[k] for k in r})
                    self.assertEqual(score(r,steps,cmd),branch['reward'])
                    meta = dict(seed=seed,speed=cmd,start=x)
                    _,_,movement = measure(path,meta,'after')
                    self.assertAlmostEqual(r['dx2'],movement['rear2_dx180_mm'])
                    self.assertAlmostEqual(r['wheel2'],movement['rear2_wheel_dx180_mm'])
                    self.assertGreaterEqual(r['instant_gap'],r['load_gap'])
            for a,v in ((read(BASELINE),v),(initial(),.75),(initial(),.78)):
                save(path,a)
                self.assertEqual(run_episode(BASELINE,seed,v,x),run_episode(path,seed,v,x))

    def test_joint_cost(self):
        r = dict(park=1,active=1,hit=1,bias=1.,actual=.505,air=72,support=100,
                 std=.144,maximum=.76,span=.65,normal=50.,up=48.,load_gap=22.,instant_gap=60.,
                 peak=40.,front=40.,rear=8.,front1=38.,edge=-1.,up2=2.,pitch=14.,
                 dx1=90.,dx2=90.,dx3=90.,dx4=90.,wheel2=140.,jx3=-2.,rear2_ms=8.)
        steps = [dict(active=1,crossed=1)]*4
        for delta in (dict(rear=12.,up=52.),dict(front1=42.),dict(load_gap=24.),
                      dict(instant_gap=64.),dict(span=.72),dict(std=.151),dict(maximum=.86),
                      dict(bias=-8.),dict(bias=5.),dict(hit=0),dict(active=0),
                      dict(park=0,actual=None,front=None)):
            self.assertLess(score(r|delta,steps,.5),score(r,steps,.5))
        for delta in (dict(dx2=40.),dict(wheel2=82.),dict(jx3=-12.),
                      dict(pitch=15.),dict(rear2_ms=100.)):
            self.assertLess(score(r|delta,steps,.58),score(r,steps,.58))
        capped = dict(dx2=120.,wheel2=180.)
        self.assertEqual(score(r|capped,steps,.58),
                         score(r|dict(dx2=160.,wheel2=220.),steps,.58))


if __name__=='__main__':
    unittest.main()
