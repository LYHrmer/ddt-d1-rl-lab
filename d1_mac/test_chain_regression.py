"""Verify the native and packaged Chain controllers against Blend.

python -m d1_mac.test_chain_regression .mac-cache/chain-check --workers 2
"""
import unittest
from unittest.mock import patch

from .grip_blend import Blend, signatures as prior_signatures
from .sprint_audit import measure
from .test_blend_regression import BLEND, PairedRegression
from .test_conditional_regression import Release, main, read, session_factory


def native_policy(previous):
    if previous:
        return 'blend', Blend, prior_signatures
    from .grip_chain import Chain, signatures
    return 'chain', Chain, signatures


CHAIN = Release(
    BLEND.results.parent / 'stair_chain', BLEND.results / 'regression.json',
    'a9d79554434e7d1aa9b4fd94e3b797c3db3572ca21f67667ed9703b203e3185f',
    '1c4db32', 'Blend', 'Chain', native_policy, keep_web_rows=True,
)


class MotorRegression(PairedRegression):
    """Fixed tests for controllers with a delayed axle torque request."""

    def assert_no_recovery(self, include):
        # A requested split is applied one tick later. Check the physical
        # allocator too, independently of the policy's own action counters.
        with patch('d1_mac.step_env.split_wheel_drive', side_effect=AssertionError('unexpected transfer')):
            super().assert_no_recovery(include)

    def test_constant_speed_and_braking(self):
        trials = read(self.release.results / 'regression.json')['native_pair']['rows']
        policy, expected, _ = self.release.native(False)
        session = session_factory(policy, expected)
        with patch('d1_mac.step_env.split_wheel_drive', side_effect=AssertionError('unexpected transfer')):
            result = measure(((5., 10),), session=session)
        speed = next(r['current'] for r in trials if r['route'] == 'flat' and r['speed'] == 5.)
        self.assertTrue(result['stopped'])
        self.assertEqual(result['cruise_mps'], speed['actual_mps'])
        self.assertEqual(result['brake_m'], speed['brake_m'])


class TestChainRegression(MotorRegression, unittest.TestCase):
    release = CHAIN


if __name__ == '__main__':
    main(CHAIN, __doc__)
