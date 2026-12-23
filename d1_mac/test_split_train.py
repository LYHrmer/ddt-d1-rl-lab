import tempfile
from pathlib import Path
import unittest

import numpy as np

from .pace_run import run_episode
from .split_policy import LEGS, SIZES, SplitLift, initial, load_split, save
from .split_train import BANDS, paired, sample, score


class Prior:
    def timing(self, obs):
        return np.zeros(2)

    def reset(self):
        pass

    def step(self, body, wheel, edges):
        if not edges:
            return np.zeros(6)
        return np.array([0., -.2, 3.25, .1, -.3, 1.9])


class SplitTest(unittest.TestCase):
    def test_separate_heads_and_no_wheel_copy(self):
        args = ([.49,.47,.02,0.,0.], .35, [(.27,.05)])
        def action(w):
            lift = SplitLift(Prior(),w)
            lift.inertial = .48
            return lift.step(*args)
        a = initial()
        b = a.copy()
        b[:SIZES[0]] = 0.
        u, v = action(a),action(b)
        np.testing.assert_array_equal(u[LEGS], v[LEGS])
        np.testing.assert_array_equal(v[2::3], 0.)
        self.assertTrue(u[2::3].any())
        c = a.copy()
        c[SIZES[0]:] = 0.
        np.testing.assert_array_equal(action(c)[2::3], u[2::3])
        self.assertTrue(np.any(action(c)[LEGS] != u[LEGS]))

    def test_no_camera_or_braking(self):
        lift = SplitLift(Prior(), initial())
        self.assertFalse(lift.step([.5,.4,.1,0.,0.],.3,[]).any())
        self.assertFalse(lift.step([0.],0.,[(.2,.05)]).any())
        self.assertEqual((lift.ema, lift.previous_error), (0.,0.))
        self.assertEqual(lift.drive([.5,0.,0.,0.,0.],.4,[(.15,.11)]),0.)

    def test_round_trip_and_training_fork_match_deployment(self):
        w = initial()
        perturb = np.random.default_rng(7).normal(0.,.006,w.shape)
        task = ((.496,.065,42,0), 'low',w,perturb,True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trial.npz'
            for result in paired(task):
                actual = w+result['sign']*perturb
                save(path, actual)
                with np.load(path,allow_pickle=False) as f:
                    self.assertNotIn('pace',f)
                    data = dict(f)
                policy = load_split(data, None)
                np.testing.assert_array_equal(actual,policy.weight)
                self.assertIs(policy.prior.timing.__self__,policy)
                row,steps,_ = run_episode(path,42,.496,.065)
                self.assertAlmostEqual(result['speed_mps'],row['traverse_mps'],places=10)
                self.assertAlmostEqual(result['reward'],score(row,steps,.496,True),places=10)
            for key in ('legs','drive','timing'):
                with self.assertRaises(ValueError):
                    load_split(data|{key:np.full_like(data[key],np.nan)},None)
                with self.assertRaises(ValueError):
                    load_split(data|{key:data[key].T},None)

    def test_hard_starts_stay_in_band(self):
        rng = np.random.default_rng(8)
        for band,(lo,hi) in BANDS.items():
            for v,x in ((lo,.35),(hi,-.35)):
                queue = [dict(speed=v,x=x,episode=7,seed=43,reward=9.)]
                for idx in range(4):
                    vel,pos,seed,src = sample(rng,band,idx,3,queue)
                    self.assertTrue(lo <= vel < hi and abs(pos)<=.35)
                    self.assertEqual(src,7 if idx==1 else 0)
                    self.assertIn(seed,(41,42,43))


if __name__=='__main__':
    unittest.main()
