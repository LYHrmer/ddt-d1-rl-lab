from pathlib import Path
import tempfile
import unittest

import numpy as np

from .pace_run import run_episode
from .split_audit import SupportAudit
from .smooth_policy import BASELINE, SHAPE, initial, load_smooth, mix, save
from .smooth_train import metrics, paired, score


class SmoothTrainingTests(unittest.TestCase):
    def test_zero_exactly_matches_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'zero.npz'
            save(path, np.zeros(SHAPE))
            args = 41,.4791,.04
            before = run_episode(BASELINE,*args,audit_type=SupportAudit)
            after = run_episode(path,*args,audit_type=SupportAudit)
            self.assertEqual(before,after)

    def test_training_pair_and_replay_match(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'policy.npz'
            w = initial()
            eps = np.random.default_rng(60).normal(0.,.003,SHAPE)
            for r in paired(((.776,.153,42,0),'fast',w,eps)):
                save(path,w+r['sign']*eps)
                with np.load(path,allow_pickle=False) as data:
                    lift = load_smooth(data,None)
                    self.assertIs(lift.base.control.__self__,lift)
                    self.assertIs(lift.base.prior.timing.__self__,lift.base)
                row,steps,_ = run_episode(path,42,.776,.153,audit_type=SupportAudit)
                self.assertFalse(r['early'])
                m = metrics(row,steps)
                self.assertEqual({k:r[k] for k in m},m)
                self.assertAlmostEqual(score(m,steps,.776),r['reward'])

    def test_stopped_policy_and_nonfinite_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'policy.npz'
            w = initial()
            save(path,w)
            with np.load(path,allow_pickle=False) as d:
                lift = load_smooth(d,None)
            lift.inertial = .8
            self.assertFalse(lift.step([0.],0.,[(.30,.05)]).any())
            self.assertEqual(lift.inertial,0.)
            for bad in (w[0],np.full_like(w,np.nan)):
                with self.assertRaises(ValueError):
                    lift.weight = bad
                with self.assertRaises(ValueError):
                    save(path,bad)
            self.assertEqual(mix(.45),0.)
            self.assertAlmostEqual(mix(.65),.5)
            self.assertEqual(mix(.80),1.)

    def test_smoother_lower_force_and_clearer_earn_more(self):
        steps = [dict(active=1,front_edge_mm=2.,rear_edge_mm=3.)]*4
        r = dict(park=1,active=1,hit=1,actual=.78,bias=0.,air=70,support=90,
                 pitch=14.,std=.12,span=.55,up=40.,normal=44.,edge=-2.,
                 edge2=3.,edge3=5.,up2=2.,up3=3.)
        for k,val in [('pitch',17.),('std',.14),('span',.7),('up2',12.),('up3',9.),
                      ('edge2',-4.),('edge3',0.),('hit',0),('bias',9.),('active',0),('park',0)]:
            self.assertGreater(score(r,steps,.78),score(r|{k:val},steps,.78))


if __name__=='__main__':
    unittest.main()
