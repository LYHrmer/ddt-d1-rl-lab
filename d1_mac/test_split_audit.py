"""Regression, sampling, support-force and typical-replay tests for the paired D1 audit."""
from collections import defaultdict
import csv
import unittest

import mujoco as mj
import numpy as np

from . import split_audit as audit


class TestSplitAudit(unittest.TestCase):
    def test_disjoint_stratified_suite_and_exact_regressions(self):
        archived = {}
        for file in ('pairs.csv', 'regression/pairs.csv'):
            with (audit.BASELINE.parent/file).open() as f:
                for r in csv.DictReader(f):
                    archived[int(r['case'])] = (float(r['speed']), float(r['offset']),
                                                 int(r['seed']), float(r['start']))
        self.assertEqual(len(archived), 902)
        self.assertEqual({i: spec[1:] for i, spec in audit.cases(True)}, archived)
        suite = list(audit.cases())
        self.assertEqual(len(suite), 360)
        self.assertEqual(suite, list(audit.cases()))
        self.assertEqual(set(dict(suite)), set(range(3814, 4174)))
        self.assertTrue(set(archived.values()).isdisjoint(spec[1:] for _, spec in suite))
        groups = defaultdict(list)
        for _, (band, v, offset, seed, x) in suite:
            self.assertEqual(offset, 0.)
            groups[band, seed].append((v, 2.-x))
        for band, lo, hi in audit.BANDS:
            for seed in (41, 42, 43):
                v, d = np.array(groups[band, seed]).T
                for values, a, b in ((v, lo, hi), (d, 1.65, 2.35)):
                    bins = np.floor(40*(values-a)/(b-a))
                    np.testing.assert_array_equal(np.sort(bins), np.arange(40))

    def test_force_projection_including_friction_against_free_joint(self):
        # The free sphere has exactly one contact with a sloping plane. Its
        # translational constraint force is independently available in world axes.
        m = mj.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom type="plane" size="2 2 0.01" euler="0 30 0"/>
          <body pos="0 0 0.115"><freejoint/>
            <geom type="sphere" size="0.1" mass="10"/>
          </body></worldbody></mujoco>""")
        d = mj.MjData(m)
        d.qvel[:3] = (.4, 0., -.2)
        mj.mj_forward(m, d)
        self.assertEqual(d.ncon, 1)
        c, force = d.contact[0], np.zeros(6)
        mj.mj_contactForce(m, d, 0, force)
        self.assertGreater(abs(force[0]*c.frame[2] - d.qfrc_constraint[2]), 10.)
        self.assertAlmostEqual(audit.vertical_force(c, force, 1), d.qfrc_constraint[2])
        self.assertAlmostEqual(audit.vertical_force(c, force, 0), -d.qfrc_constraint[2])

    def test_recorded_pace_unchanged_and_incomplete_crossings_masked(self):
        i, spec = next(audit.cases(True))
        pair, rows, steps = audit.paired((i, spec, audit.BASELINE))
        self.assertTrue(all(pair['delta_'+k] == 0 for k in (*audit.pace.MEASURES, *audit.MEASURES)))
        self.assertEqual(pair['active_within_lower_impulses'], 0)
        with (audit.BASELINE.parent/'pairs.csv').open() as f:
            published = next(r for r in csv.DictReader(f) if int(r['case']) == i)
        for key in ('traverse_mps', 'traverse_rmse_mps', 'total_impulse_ns'):
            self.assertAlmostEqual(float(published['after_'+key]), rows[0][key])
        self.assertAlmostEqual(rows[0]['upward_impulse_ns'],
                               sum(s[a+'_upward_impulse_ns'] for s in steps[:4] for a in audit.pace.AXLES))
        self.assertGreater(rows[0]['upward_impulse_ns'], 0)
        row = rows[1]
        for v, expected in ((.449, 'underspeed'), (.45, 'within'), (.55, 'within'), (.551, 'overspeed')):
            row.update(speed=.5, traverse_mps=v)
            audit.annotate(row, steps[4:])
            self.assertEqual(row[expected], 1)
            self.assertEqual(sum(row[k] for k in audit.FLAGS), 1)
            self.assertAlmostEqual(row['bias_mps'], v-.5)
        steps[7]['rear_edge_mm'] = None
        row.update(traverse_mps=None, active_pass=0)
        audit.annotate(row, steps[4:])
        self.assertEqual(sum(row[k] for k in audit.FLAGS), 0)
        self.assertIsNone(row['upward_impulse_ns'])
        self.assertIsNone(row['total_impulse_ns'])
        self.assertIsNone(row['bias_mps'])
        partial = dict(pair)
        for key in (*audit.pace.FLAGS, *audit.pace.MEASURES, *audit.FLAGS, *audit.MEASURES):
            partial['after_'+key] = row[key]
        audit.differences(partial)
        s = audit.summarize([pair, partial])
        self.assertEqual(s['active_within_lower_impulses'], 0)
        self.assertEqual(s['both_active'], 1)
        self.assertEqual(s['after']['bias_pct']['valid'], 1)
        self.assertEqual(s['delta']['upward_impulse_ns']['missing'], 1)

    def test_representative_median_and_tie_break(self):
        pairs = [dict(case=i, split='low', both_active=int(i != 5), seed=42,
                      speed=.51, start=.1, after_traverse_rmse_mps=v, after_total_impulse_ns=23.)
                 for i, v in [(6, .1), (2, .1), (1, .8), (7, .05), (5, .1)]]
        self.assertEqual(audit.representative(pairs, 'low'), dict(case=2, seed=42, speed=.51, x=.1))
        self.assertIsNone(audit.representative(pairs, 'fast'))


if __name__ == '__main__':
    unittest.main()
