"""Training, full simulator replay, motor delay and frozen endpoint parity."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .advance_policy import BASELINE, blend, initial, load_advance, save
from .advance_train import motion, paired, score
from .pace_run import run_episode
from .smooth_diagnose import neighborhood
from .split_audit import SupportAudit


class AdvanceTrainingTests(unittest.TestCase):
    def test_blend_continuity_and_dimensions(self):
        for cmd, desired in ((.45,(1,0,0)),(.55,(1,0,0)),(.60,(0,1,0)),
                             (.675,(0,.5,.5)),(.75,(0,0,1)),(.80,(0,0,1))):
            np.testing.assert_allclose(blend(cmd),desired)
            np.testing.assert_allclose(blend(cmd-1.e-9),blend(cmd+1.e-9),atol=1.e-6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'advance.npz'
            w = initial()
            save(path,w)
            with np.load(path,allow_pickle=False) as raw:
                actor = load_advance(raw,None)
            self.assertIs(actor.base.control.__self__,actor)
            self.assertIs(actor.base.prior.timing.__self__,actor.base)
            self.assertFalse(actor.step([0.],0.,[(.30,.05)]).any())
            for bad in (w[1],np.full_like(w,np.nan)):
                with self.assertRaises(ValueError):
                    actor.weight = bad
                with self.assertRaises(ValueError):
                    save(path,bad)

    def test_fast_endpoint_exactly_matches_smooth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'advance.npz'
            save(path,initial())
            for speed in (.75,.783):
                args = 41,speed,.152
                self.assertEqual(run_episode(BASELINE,*args,audit_type=SupportAudit),
                                 run_episode(path,*args,audit_type=SupportAudit))

    def test_training_replay_and_progress(self):
        _,seed,speed,x = next(neighborhood())
        w = initial()
        eps = np.random.default_rng(7).normal(0.,.002,w.shape)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'advance.npz'
            for r in paired(((speed,x,seed,0),'focus',w,eps)):
                self.assertFalse(r['early'])
                save(path,w+r['sign']*eps)
                row,steps,frames = run_episode(path,seed,speed,x,True,audit_type=SupportAudit)
                full = motion(row,steps,[s['q'][0] for s in frames])
                self.assertEqual({k:r[k] for k in full},full)
                self.assertEqual(r['reward'],score(full,steps,speed))
                for key,value in [('dx2',0.),('rear',180.),('pitch',23.),
                                  ('bias',11.),('std',.22),('active',0),('park',0)]:
                    self.assertGreater(r['reward'],score(full|{key:value},steps,speed))

    def test_failed_approach_has_displacement_but_no_speed_or_clearance(self):
        _,seed,v,x = next(neighborhood())
        row,steps,frames = run_episode(BASELINE,seed,v,x,True,audit_type=SupportAudit)
        r = motion(row,steps,[s['q'][0] for s in frames])
        self.assertFalse(r['hit'])
        self.assertIsNone(r['actual'])
        self.assertIsNone(r['edge2'])
        self.assertAlmostEqual(r['dx2'],51.41981563,places=5)
        self.assertTrue(np.isfinite(score(r,steps,v)))


if __name__=='__main__':
    unittest.main()
