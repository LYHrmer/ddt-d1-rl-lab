import tempfile
from pathlib import Path
import unittest
import numpy as np

from .pace_policy import PaceLift, SHAPE
from .pace_train import (BASE, advance, finish, fork, initiate, paired, quality,
                         sample, save, score)
from .pace_run import run_episode
from .pace_select import development, rank


class PaceTraining(unittest.TestCase):
    def test_zero_matches_baseline_with_replay(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/'zero.npz'
            save(file,np.zeros(SHAPE))
            baseline = run_episode(BASE,42,.766,.1)
            row, steps, frames = run_episode(file,42,.766,.1,record=True)
            self.assertEqual(baseline[:2], (row,steps))
            self.assertTrue(frames)
            self.assertEqual(row['active_pass'], 1)

    def test_fork_preserves_actual_state_and_matches_full_run(self):
        initial = np.zeros(SHAPE)
        state = initiate(.783,-.09,43,initial)
        self.assertFalse(advance(state,165))
        p, d, s = state
        self.assertTrue(d.lift.prior.plans)
        self.assertGreater(s.audit.count,0)
        self.assertTrue(s.audit.stairs[0].touch[0])
        other = fork(state)
        test = finish(other,initial)
        self.assertEqual(p.tick,165)
        self.assertEqual(s.audit.count,1650)
        self.assertTrue(np.any(p.io.last_clipped))
        self.assertEqual(finish(state,initial),test)
        row, steps, _ = run_episode(BASE,43,.783,-.09)
        self.assertAlmostEqual(test['reward'],score(row,steps,.783),places=10)
        self.assertAlmostEqual(test['speed_mps'],row['traverse_mps'],places=10)

    def test_perturbed_pair_shares_prefix(self):
        old = dict(speed=.765, distance_m=2.03, seed=43, at_ms=3830, episode=81)
        task = sample(np.random.default_rng(467),3,[old])
        self.assertEqual(task[-1],81)
        self.assertNotEqual(task[-2],0.)
        self.assertIn(task[3],range(175,185))
        a,b = paired((task,np.zeros(SHAPE),np.zeros(SHAPE),False))
        self.assertEqual(a|dict(sign=-1),b)
        self.assertEqual(a['fork_tick'],task[3])

    def test_inactive_and_missing_do_not_earn_clearance(self):
        step = dict(crossed=1, rear_active=1,rear_margin_mm=3.,rear_impulse_ns=0.,rear_support_ms=90.)
        self.assertEqual(quality(step,'rear'),2.35)
        for override in (dict(crossed=0),dict(rear_active=0),dict(rear_margin_mm=None)):
            self.assertEqual(quality(step|override,'rear'),0.)
        self.assertLess(quality(step|dict(rear_impulse_ns=80.),'rear'),quality(step,'rear'))
        self.assertLess(quality(step|dict(rear_margin_mm=-20.),'rear'),quality(step,'rear'))

    def test_history_feedback_and_reset(self):
        class Prior:
            def reset(self):
                pass
            def step(self,*args):
                return np.array([0., -.20, 3.25, .1, -.3, 1.9])
        w = np.zeros(SHAPE)
        w[4,11] = 2.
        controller = PaceLift(Prior(),w)
        body = [.78, .75, .03, 0., 0.]
        output = [controller.step(body,.5,[])[4] for _ in range(4)]
        self.assertEqual(output,[-.3,-.3,-.3,-.4])
        self.assertFalse(controller.step([0.],0.,[]).any())
        self.assertEqual(controller.step(body,.5,[])[4],-.3)
        with self.assertRaises(ValueError):
            PaceLift(Prior(),np.ones((2,4)))
        with self.assertRaises(ValueError):
            PaceLift(Prior(),np.full(SHAPE,np.nan))

    def test_selection_requires_active_success(self):
        good = dict(active=108, parked=108, support=108, cost=8.)
        self.assertGreater(rank(good),rank(good|dict(active=107,cost=1.)))
        self.assertEqual(len(set(development())),108)


if __name__=='__main__':
    unittest.main()
