"""The balance return must never reward moving an impact to the lighter axle."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .advance_policy import save
from .balance_train import BASELINE, initial, motion, paired, read, score
from .pace_run import run_episode
from .split_audit import SupportAudit


class BalanceTrainingTests(unittest.TestCase):
    def test_same_previous_and_fast_controller(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.npz'
            for w,v in ((read(BASELINE),.494),(initial(),.75),(initial(),.7992)):
                save(path,w)
                args = 43,v,-.237
                self.assertEqual(run_episode(BASELINE,*args,audit_type=SupportAudit),
                                 run_episode(path,*args,audit_type=SupportAudit))

    def test_training_pair_matches_independent_replay(self):
        w = initial()
        eps = np.random.default_rng(85).normal(0.,.003,w.shape)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.npz'
            for v,band in ((.502,'low'),(.594,'focus')):
                for result in paired(((v,.055,42,0),band,w,eps)):
                    save(path,w+result['sign']*eps)
                    row,steps,frames = run_episode(path,42,v,.055,True,audit_type=SupportAudit)
                    r = motion(row,steps,[f['q'][0] for f in frames])
                    self.assertFalse(result['early'])
                    self.assertEqual(r,{k:result[k] for k in r})
                    self.assertEqual(result['reward'],score(r,steps,v))
                    self.assertAlmostEqual(r['gap'],abs(r['front']-r['rear']))
                    self.assertAlmostEqual(r['up'],r['front']+r['rear'])
                    self.assertEqual(r['peak'],max(r['front'],r['rear']))

    def test_objective_protects_balance_speed_and_pitch(self):
        r = dict(park=1,active=1,hit=1,bias=1.,actual=.505,air=72,support=100,
                 std=.144,maximum=.76,span=.65,normal=50.,up=48.,gap=32.,peak=40.,
                 front=40.,rear=8.,front1=38.,edge=-1.,up2=2.,pitch=14.,
                 dx1=90.,dx2=90.,dx3=90.,dx4=90.)
        steps = [dict(active=1,crossed=1)]*4
        for delta in (dict(front=45.,rear=3.,gap=42.,peak=45.,front1=43.),
                      dict(rear=18.,up=58.,gap=22.),dict(front=43.,up=51.,gap=35.,peak=43.),
                      dict(span=.72),dict(std=.151),dict(maximum=.86),dict(bias=-8.),
                      dict(hit=0),dict(active=0),dict(park=0,actual=None,front=None)):
            self.assertLess(score(r|delta,steps,.5),score(r,steps,.5))
        for delta in (dict(dx2=40.),dict(pitch=15.)):
            self.assertLess(score(r|delta,steps,.6),score(r,steps,.6))


if __name__=='__main__':
    unittest.main()
