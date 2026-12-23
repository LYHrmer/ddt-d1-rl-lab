"""Time alignment, observation masking and backward compatibility of confidence control."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .confidence_policy import BASELINE, SIZE, ConfidenceMap, inputs, save
from .confidence_train import TargetAudit, anchor, development, measure, parameters, sample, SEED
from .confidence_trace import measure as detailed
from .robust_env import run_episode
from .timing import TimingDriver


class ConfidenceTests(unittest.TestCase):
    def test_history_age_and_motion(self):
        m = ConfidenceMap()
        track = [1.,.050,25,10]
        m.travel = .4
        m.tracks = [track]
        m.history = {id(track):(track,[(1.,.05,i) for i in range(0,30,5)])}
        m.last_tick = 27
        np.testing.assert_allclose(m.uncertainty(.6),[0.,0.,0.])
        m.travel += .2
        self.assertEqual(m.uncertainty(.6),(1.,0.,0.))
        self.assertEqual(m.uncertainty(.4),(0.,0.,0.))
        m.last_tick += 20
        self.assertGreater(m.uncertainty(.4)[0],.7)
        m.last_tick = 27
        m.history[id(track)][1].append((1.01,.048,27))
        np.testing.assert_allclose(m.uncertainty(.4),[1.,1.5,-1.])
        m.clear()
        self.assertFalse(m.history)

    def test_missing_neighbours_and_speed_anchor(self):
        x = np.array([0.,1.,0.,0.,.5,.3])
        np.testing.assert_array_equal(inputs(x,(1.,0.,0.),.625),0.)
        x[2] = 1.+.013/.30
        self.assertAlmostEqual(inputs(x,(.6,0.,0.),.625)[5],.6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npz'
            save(path,parameters()[0])
            driver = TimingDriver(42,path,d435=True)
            self.assertIs(driver.lift.terrain,driver.map)
            trigger,gain = np.array([.16,.2]),np.ones(2)
            self.assertLess(driver.lift.refine(.6,x,trigger,gain)[0][0],.16)
            x[0] = (.75-.625)*5.
            a,b = driver.lift.refine(.6,x,trigger,gain)
            np.testing.assert_array_equal(a,trigger)
            np.testing.assert_array_equal(b,gain)
            for w in (np.full(SIZE,np.nan),np.zeros(SIZE-1)):
                with self.assertRaises(ValueError):
                    driver.lift.set_confidence(w)

    def test_baseline_reproduced_and_unmatched_retraction_audited(self):
        m = anchor(6350)
        args = m['seed'],m['speed'],m['start']
        kw = dict(scenario='combined',noise_seed=m['noise_seed'],audit_type=TargetAudit)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npz'
            save(path,np.zeros(SIZE))
            before,s1,_ = run_episode(BASELINE,*args,**kw)
            after,s2,_ = run_episode(path,*args,**kw)
            self.assertEqual(before['xs'],after['xs'])
            self.assertEqual(s1,s2)
            self.assertIsNone(s1[2]['rear_flex_ms'])
            r = measure(before,s1,m['speed'])
            self.assertAlmostEqual(r['third_dx_mm'],47.081625,places=5)
            self.assertEqual(r['gap3_ms'],180)
            self.assertEqual(r['target_front_ns'],0.)
            self.assertLess(r['jx4'],-700.)
            self.assertTrue(np.isfinite(r['reward']))

    def test_success_matches_detailed_audit(self):
        m = anchor(6350)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npz'
            save(path,parameters()[0])
            row,steps,_ = run_episode(path,m['seed'],m['speed'],m['start'],scenario=m['scenario'],
                                      noise_seed=m['noise_seed'],audit_type=TargetAudit)
            r = measure(row,steps,m['speed'])
            stats,_ = detailed(path,m,'after')
            for a,b in [('target_front_ns','front4_tread180_ns'),('target_rear_ns','rear3_tread180_ns'),
                        ('gap3_ms','no_target_tread180_ms'),('third_dx_mm','rear3_dx180_mm')]:
                self.assertAlmostEqual(r[a],stats[b])
            self.assertTrue(r['hit'])

    def test_short_tread_attenuation_requires_a_confirmed_successor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npz'
            save(path,parameters()[0],continuation=1.)
            actor = TimingDriver(42,path,d435=True).lift
            t,g = np.array([.16,.2]),np.ones(2)
            obs = np.array([0.,1.,1.+.012/.30,1.,0.,0.])
            a,b = actor.refine(.6,obs,t,g)
            np.testing.assert_array_equal(a,t)
            np.testing.assert_array_equal(b,g)
            obs[3] = 0.
            self.assertLess(actor.refine(.6,obs,t,g)[0][0],t[0])

    def test_route_recorder_does_not_read_planning_weights_as_motor_commands(self):
        from .elevation_audit import routes, run_route
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'actor.npz'
            save(path,parameters()[0])
            route = next(r for r in routes() if r['kind']=='flat')
            row,_ = run_route((path,'after',route))
            self.assertTrue(row['park_pass'])
            self.assertEqual(row['false_lift'],0)

    def test_training_and_development_separate_from_holdout(self):
        from .confidence_audit import LOCAL, SCENARIOS, cases
        rng = np.random.default_rng(SEED)
        signatures = {(m['scenario'],m['speed'],m['start'],m['sensor_seed'])
                      for suite in (*SCENARIOS,*LOCAL) for m in cases(suite)}
        for group in [list(development())]+[list(sample(rng,i)) for i in range(1,41)]:
            for _,mode,_,v,x,_,sensor in group:
                self.assertNotIn((mode,v,x,sensor),signatures)


if __name__=='__main__':
    unittest.main()
