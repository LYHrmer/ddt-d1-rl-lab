"""The opt-in recorder must match the original down to every contact integral."""
from pathlib import Path
import unittest

import numpy as np

from .confidence_audit import get_case
from .confidence_holdout import cases
from .confidence_train import TargetAudit
from .efficient_kernel import fast_audit
from .elevation_audit import StairAudit
from .robust_env import run_episode

WEIGHTS = Path(__file__).parent/'results/confidence/fit/final.npz'


class SinglePassTests(unittest.TestCase):
    def check_parity(self, audit, case):
        def evaluate(cls):
            return run_episode(WEIGHTS, case['seed'], case['speed'], case['start'],
                               scenario=case['scenario'], noise_seed=case['noise_seed'],
                               sensor_seed=case['sensor_seed'], audit_type=cls)
        fast = fast_audit(audit)
        self.assertIsNot(fast,audit)
        row, steps, _ = evaluate(audit)
        fused, details, _ = evaluate(fast)
        self.assertEqual(steps,details)
        if 'tread' in row:
            np.testing.assert_array_equal(row.pop('tread'),fused.pop('tread'))
        self.assertEqual(row,fused)
        return row

    def test_measured_progress_and_support(self):
        row = self.check_parity(TargetAudit,get_case('prior_combined',6350))
        self.assertEqual(row['active_pass'],1)
        row = self.check_parity(StairAudit,get_case('prior_clean',6320))
        self.assertEqual(row['active_pass'],1)

    def test_stall_and_termination(self):
        case = next(r for r in cases('combined') if r['case']==6570)
        row = self.check_parity(StairAudit,case)
        self.assertFalse(row['active_pass'])
        row = self.check_parity(TargetAudit,get_case('prior_combined',6270))
        self.assertTrue(row['term'])

    def test_new_audit_classes_require_opt_in(self):
        class Custom(TargetAudit):
            pass
        self.assertIs(fast_audit(Custom),Custom)
        self.assertIs(fast_audit(fast_audit(TargetAudit)),fast_audit(TargetAudit))


if __name__=='__main__':
    unittest.main()
