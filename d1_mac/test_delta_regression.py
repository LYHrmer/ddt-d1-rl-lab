"""Verify the native and packaged Delta controllers against Chain.

python -m d1_mac.test_delta_regression .mac-cache/delta-check --workers 2
"""
import unittest

from .grip_chain import Chain, signatures as prior_signatures
from .test_chain_regression import CHAIN, MotorRegression
from .test_conditional_regression import Release, main, read


def native_policy(previous):
    if previous:
        return 'chain', Chain, prior_signatures
    from .grip_delta import Delta, signatures
    return 'delta', Delta, signatures


DELTA = Release(
    CHAIN.results.parent / 'stair_delta', CHAIN.results / 'regression.json',
    '3d4205960b0e32d7049827793daa760b8d0f6374f54d69d95274ca28ffe1140c',
    '0c32f19', 'Chain', 'Delta', native_policy, keep_web_rows=True,
)


class TestDeltaRegression(MotorRegression, unittest.TestCase):
    release = DELTA

    def test_steady_eight_cm_does_not_trigger_recovery(self):
        # The steady sweep guards integration. It cannot establish whether
        # changing actions during braking improves a difficult transition.
        self.assert_no_recovery(lambda row: row['route'] == 'stairs_80')

    def test_crowd_and_jump_energy_baselines(self):
        data = read(self.release.results / 'regression.json')
        old = read(self.release.previous)
        self.assertEqual(data['wasm_full_grip']['record'], old['wasm_full_grip']['record'])
        for engine, count in (('native', 183), ('wasm', 24)):
            with self.subTest(engine=engine):
                crowd = data['crowd'][engine]
                self.assertGreater(crowd['min_pedestrian_gap_m'], .62)
                groups = data['jump']['groups']
                self.assertEqual(sum(g['settled'] for k, g in groups.items()
                                     if k.startswith(engine + '_')), count)
                nominal = groups[engine + '_eval']
                report = data['jump_savings'][engine]
                self.assertEqual(report['matched'], nominal['total'])
                for key, values in report['means'].items():
                    self.assertAlmostEqual(values['current'], nominal[key]['mean'])
                    savings = 100 * (1 - values['current'] / values['baseline'])
                    self.assertAlmostEqual(values['reduction_pct'], savings)
                    self.assertGreater(savings, 0.)

    def test_fixed_terrain_and_contact_support(self):
        data = read(self.release.results / 'regression.json')
        pair = data['native_pair']
        self.assertTrue(pair['speed_transitions_match'])
        self.assertTrue(pair['direction_changes_match'])
        self.assertEqual(pair['identical'], len(pair['rows']))
        for row in pair['rows']:
            self.assertEqual(row['previous'], row['current'])
        for row in data['native_sweep']['rows']:
            before, after = row['previous'], row['current']
            with self.subTest(route=before['route'], speed=before['speed']):
                self.assertEqual(before, after)
                if after['route'] == 'stairs_80':
                    self.assertTrue(after['passed'])
                    self.assertGreater(after['upward_Ns'], 0.)


if __name__ == '__main__':
    main(DELTA, __doc__)
