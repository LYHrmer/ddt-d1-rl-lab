"""Re-run the fixed courses, stair scans, pedestrians and jumps for Horizon.

python -m d1_mac.test_horizon_regression .mac-cache/horizon-check --workers 2
"""
import unittest

from .grip_conditional import Conditional, signatures as prior_signatures
from .test_conditional_regression import CONDITIONAL, SWEEP, Release, check, main, nominal, read


def native_policy(previous):
    if previous:
        return 'conditional', Conditional, prior_signatures
    from .grip_horizon import Horizon, signatures
    return 'horizon', Horizon, signatures


HORIZON = Release(
    CONDITIONAL.results.parent / 'stair_horizon', CONDITIONAL.results / 'regression.json',
    '7c858fb198c2c4833f20d025ce296bd7306d4b6ee90babcd353732add2480e6f',
    'd012f86', 'Conditional', 'Horizon', native_policy, keep_web_rows=True,
)


class TestHorizonRegression(unittest.TestCase):
    def test_fixed_suite(self):
        check(read(HORIZON.results / 'regression.json'), HORIZON)

    def test_prior_reproduction(self):
        # Reproduce the actual Conditional side, including the two old failures.
        prior = read(HORIZON.previous)
        result = read(HORIZON.results / 'regression.json')
        self.assertEqual(result['native_reference'], HORIZON.reference)
        for group in ('native_pair', 'native_sweep'):
            old = [r['current'] for r in prior[group]['rows']]
            replay = [r['previous'] for r in result[group]['rows']]
            self.assertEqual(old, replay)
        self.assertEqual(result['navigator_pair']['conditional'], prior['navigator_pair']['conditional'])

    def test_navigation_sweep(self):
        pair = read(HORIZON.results / 'regression.json')['navigator_pair']
        commands = {(k, v/100) for k in SWEEP for v in range(45, 81, 5)}
        for key, name in (('previous', 'conditional'), ('current', 'horizon')):
            rows = [p[key] for p in pair['rows']]
            self.assertEqual({(r['route'], r['v']) for r in rows}, commands)
            self.assertEqual(len(rows), 48)
            self.assertEqual(nominal.sweep_stats(rows), pair[name])


if __name__ == '__main__':
    main(HORIZON, __doc__)
