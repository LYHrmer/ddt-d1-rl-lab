from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from .ablation_train import (SEEDS, ARMS, PAIRS, UPDATES, SWITCH, Learner, pt, schedule,
                             train_pair, worker, save, old_score)
from .ablation_eval import cases, seen
from .pace_run import run_episode
from .pace_policy import DIRECT_BOUNDS, PaceLift, SHAPE


class Prior:
    def reset(self):
        self.active_plan = [object(),object()]

    def step(self,*args):
        return np.array([0.,-.20,3.25,.1,-.3,1.9])


class MatchedTraining(unittest.TestCase):
    def test_one_decision_per_axle_per_measured_edge(self):
        w = np.zeros(SHAPE)
        w[:,2] = 1.
        p = PaceLift(Prior(),w,'hold')
        body = [.75,0.,0.,0.,0.]
        a = p.step(body,.5,[])
        p.inertial = .75
        np.testing.assert_array_equal(p.step(body,.5,[]),a)
        p.prior.active_plan[0] = object()
        b = p.step(body,.5,[])
        np.testing.assert_array_equal(a[3:],b[3:])
        self.assertTrue(np.all(b[:3]!=a[:3]))
        p.reset()
        np.testing.assert_array_equal(a,p.step(body,.5,[]))

    def test_direct_head_replaces_prior_and_allows_full_travel(self):
        w = np.zeros(SHAPE)
        p = PaceLift(Prior(),w,'direct')
        body = [.75,0.,0.,0.,0.]
        self.assertFalse(p.step(body,.5,[]).any())
        w[:,0] = 100.
        np.testing.assert_allclose(p.step(body,.5,[]),DIRECT_BOUNDS)
        with self.assertRaises(ValueError):
            PaceLift(Prior(),w,'bogus')

    def test_disjoint_approaches_and_matched_sampling(self):
        dev, test = set(cases('dev')), set(cases('test'))
        self.assertEqual((len(dev),len(test)),(24,120))
        self.assertFalse(dev & test)
        def strata(approaches):
            return Counter((p,v>=.75,v<.55) for p,v,x in approaches)
        for seed in SEEDS:
            starts,order = schedule(seed)
            self.assertEqual(sorted(order),list(range(UPDATES)))
            self.assertNotEqual(order.tolist(),list(range(UPDATES)))
            self.assertEqual(sum(i>=SWITCH for i in order),UPDATES-SWITCH)
            ordinary = {(p,v,x) for batch in starts for v,x,p,*_ in batch}
            self.assertFalse(ordinary & (dev|test))
            self.assertTrue(set(seen(seed))<=ordinary)
            self.assertEqual(strata(dev),strata(seen(seed)))

    def test_hard_replay_source_and_exploration_independence(self):
        starts,order = schedule(SEEDS[0])
        eps = np.random.default_rng(19).normal(size=(PAIRS,*SHAPE))
        def tasks(arm):
            m = Learner(arm)
            for i in range(8):
                m.queue.append(dict(distance_m=2.,speed=.78,seed=42,at_ms=3600,
                                    difficulty=i,episode=i+1))
            return list(m.tasks(SEEDS[0],1,starts,order,eps))
        ordinary,hard = tasks('no_hard'),tasks('full')
        for i,(a,b) in enumerate(zip(ordinary,hard)):
            np.testing.assert_array_equal(a[3],b[3])
            if i%4==3:
                self.assertEqual(a[1][-1],0)
                self.assertIn(b[1][-1],(7,8))
            else:
                self.assertEqual(a[1],b[1])

    def test_cached_prefix_and_saved_rollouts(self):
        w = np.zeros(SHAPE)
        eps = np.random.default_rng(5).standard_normal(SHAPE)*.05
        args = (.78,-.05,43,0,0.,0)
        batch = [(arm,args,w,eps,False) for arm in ARMS[:4]]
        cached = worker(batch)
        with TemporaryDirectory() as folder:
            for item in batch:
                arm = item[0]
                direct = train_pair(pt.initiate(*args[:3],w),*item[1:2],arm,*item[2:])
                self.assertEqual(direct,cached[arm])
                path = Path(folder)/'test.npz'
                save(path,w+eps,arm)
                row,steps,_ = run_episode(path,43,.78,-.05)
                if not direct[0]['early']:
                    scorer = old_score if arm=='old_reward' else pt.score
                    self.assertAlmostEqual(direct[0]['reward'],scorer(row,steps,.78,False))
                    self.assertEqual(direct[0]['active'],row['active_pass'])
        self.assertNotEqual(cached['full'][0]['reward'],cached['old_reward'][0]['reward'])


if __name__=='__main__':
    unittest.main()
