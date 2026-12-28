"""Verify the native and packaged Blend controllers against Horizon.

python -m d1_mac.test_blend_regression .mac-cache/blend-check --workers 2
"""
import unittest

from .grip_horizon import Horizon, signatures as prior_signatures
from .test_conditional_regression import (
    SWEEP, Release, check, main, nominal, read, run_course, session_factory, terrain,
)
from .test_horizon_regression import HORIZON


def native_policy(previous):
    if previous:
        return 'horizon', Horizon, prior_signatures
    from .grip_blend import Blend, signatures
    return 'blend', Blend, signatures


BLEND = Release(
    HORIZON.results.parent / 'stair_blend', HORIZON.results / 'regression.json',
    '9631fe0fd1544e9ca2c6722ee0bd8d5f5684252a47349d7d58731f1f46e867e9',
    'b4ad1ce', 'Horizon', 'Blend', native_policy, keep_web_rows=True,
)


class PairedRegression:
    """Checks for releases archiving paired native and Navigator measurements."""
    release: Release

    def test_fixed_suite(self):
        check(read(self.release.results / 'regression.json'), self.release)

    def test_prior_reproduction(self):
        prior = read(self.release.previous)
        result = read(self.release.results / 'regression.json')
        self.assertEqual(result['native_reference'], self.release.reference)
        for group in ('native_pair', 'native_sweep', 'navigator_pair'):
            old = [r['current'] for r in prior[group]['rows']]
            replay = [r['previous'] for r in result[group]['rows']]
            self.assertEqual(old, replay)

    def test_navigation_sweep(self):
        pair = read(self.release.results / 'regression.json')['navigator_pair']
        commands = {(route, v/100) for route in SWEEP for v in range(45, 81, 5)}
        self.assertEqual(len(pair['rows']), len(commands))
        self.assertEqual(pair['changes'], [r for r in pair['rows'] if r['previous'] != r['current']])
        for key, name in (('previous', self.release.old_web), ('current', self.release.new_web)):
            rows = [p[key] for p in pair['rows']]
            self.assertEqual({(r['route'], r['v']) for r in rows}, commands)
            self.assertEqual(nominal.sweep_stats(rows), pair[name.lower()])

    def test_previous_failures_without_deceleration(self):
        self.assert_no_recovery(lambda row: not row['passed'])

    def assert_no_recovery(self, include):
        # Recompute selected constant-speed runs without an observer. Count
        # recovery decisions separately from elementary terrain control.
        sweep = read(self.release.results / 'regression.json')['native_sweep']
        specs = {s['name']: s for s in terrain.scenarios()}
        for pair in sweep['rows']:
            if not include(pair['previous']):
                continue
            for key in ('previous', 'current'):
                row = pair[key]
                policy, expected, _ = self.release.native(key == 'previous')
                sessions = []

                def session(*args, **kwargs):
                    s = session_factory(policy, expected)(*args, **kwargs)
                    sessions.append(s)
                    return s

                with self.subTest(policy=policy, course=row['route'], speed=row['speed']):
                    spec = dict(specs[row['route']], speed=row['speed'])
                    result = run_course(spec, True, use_range=True, session=session)
                    self.assertEqual(len(sessions), 1)
                    self.assertEqual(result['trajectory_sha256'], row['trajectory_sha256'])
                    self.assertEqual(result['terminal'], row['state'])
                    grip = sessions[0].grip
                    self.assertEqual(grip.entries, 0)
                    self.assertEqual(grip.active_ticks, 0)
                    self.assertEqual(sum(map(sum, grip.counts)), 0)


class TestBlendRegression(PairedRegression, unittest.TestCase):
    release = BLEND


if __name__ == '__main__':
    main(BLEND, __doc__)
