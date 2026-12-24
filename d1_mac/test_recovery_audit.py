"""Checks on the paired mixed-terrain evaluation protocol."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from . import recovery_audit as audit


class RecoveryTests(unittest.TestCase):
    def test_independent_design_and_reused_demos(self):
        cases = dict(audit.groups())
        tasks = audit.schedule()
        self.assertEqual(len(tasks), 209)
        self.assertEqual(len(set(tasks)), len(tasks))
        self.assertEqual(len(cases), 11)
        self.assertEqual(set(audit.FRESH), set(range(30201, 30233)))
        self.assertTrue(set(audit.FRESH).isdisjoint(audit.HOLDOUT+audit.STRESS))
        self.assertEqual(cases['fresh_80'], [(i, 80, False) for i in audit.FRESH])
        self.assertEqual(cases['fresh_70'], [(i, 70, False) for i in audit.FRESH])
        self.assertEqual(cases['overlap_50'], [(i, 50, True) for i in audit.STRESS])
        self.assertIn(audit.DEMOS['28704_80'], cases['prior_80'])
        self.assertIn(audit.DEMOS['28831_70'], cases['stress_70'])

    def test_approach_uses_first_pass_and_absolute_yaw(self):
        pose = audit.Pose()
        state = SimpleNamespace(qpos=[0.], xmat=[[0.]*9])
        s = SimpleNamespace(p=SimpleNamespace(d=state, b=0),
                            world=SimpleNamespace(edges=[(14.65, .08)]))
        def observe(x, yaw):
            state.qpos[0] = x
            state.xmat[0] = [math.cos(yaw), 0., 0., math.sin(yaw), 0., 0., 0., 0., 1.]
            pose(s, None, None)

        observe(10., .7)
        observe(13.72, .1)
        observe(14., -.3)
        self.assertIsNone(pose.metrics()['approach_abs_yaw_deg'])
        observe(14.30, .7)
        observe(13.87, -.8)  # Backtracking cannot change a completed sample.
        m = pose.metrics()
        self.assertAlmostEqual(m['approach_abs_yaw_deg'], math.degrees(.2))
        self.assertAlmostEqual(m['approach_last_yaw_deg'], math.degrees(-.3))
        self.assertAlmostEqual(m['approach_peak_yaw_deg'], math.degrees(.3))
        self.assertAlmostEqual(m['yaw_rmse_deg'], math.degrees(math.sqrt(.05)))
        self.assertAlmostEqual(m['exit_yaw_rmse_deg'], math.degrees(.7))

    def test_failed_first_riser_is_never_an_artificial_zero_clearance(self):
        r = audit.trial((audit.DEMOS['28704_80'], True))
        self.assertEqual(r['terminal'], 'timeout')
        self.assertEqual(r['active'], 0)
        self.assertEqual(r['crossed'], 0)
        self.assertEqual(r['rear_edge_mm'], [None]*4)
        self.assertGreater(r['approach_abs_yaw_deg'], 1.)
        failed = audit.summary([r])
        self.assertIsNone(failed['min_rear_edge_mm'])
        self.assertIsNone(failed['mean_front_upward_impulse_ns'])
        self.assertIsNone(failed['mean_time_s'])
        self.assertEqual(failed['failed_seeds'], [28704])
        # Synthetic completion checks the paired denominator when no run
        # succeeded under both policies.
        completed = dict(r, terminal='finish', passed=True, active_pass=True,
                         active=4, crossed=4, active_by_step=[1]*4, crossed_by_step=[1]*4,
                         front_edge_mm=[3., -1., 5., 1.], rear_edge_mm=[2., 0., 4., 6.])
        result = audit.compare([dict(old=r, new=completed)])
        self.assertEqual(result['gained_active_pass'], [28704])
        self.assertEqual(result['both_passed']['trials'], 0)
        self.assertIsNone(result['both_passed']['new']['mean_time_s'])
        self.assertEqual(result['new']['min_front_edge_mm'], -1.)
        json.dumps(result, allow_nan=False)

    def test_reject_wrong_policy_and_partial_cache(self):
        with self.assertRaisesRegex(ValueError, 'stale'):
            audit.validate(dict(policy={}, baseline=True), True)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            audit.validate(dict(policy=audit.fingerprints(True), baseline=True, rows=[]), True)

    def test_fresh_layouts_are_disjoint_from_training_and_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root/'middle_validation.csv'
            (root/'assessment.csv').write_text('layout\n30201\n')
            log.write_text('layout\n28704\n28831\n28831\n')
            overlap = audit.check_layouts(dict(recovery=root))
            self.assertEqual(overlap['recovery/middle_validation.csv'],
                             dict(layouts=2, prior=[28704], stress=[28831], fresh=[]))
            log.write_text('layout\n30232\n')
            with self.assertRaisesRegex(ValueError, 'Independent'):
                audit.check_layouts(dict(recovery=root))
