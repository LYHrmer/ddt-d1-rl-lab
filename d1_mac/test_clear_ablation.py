"""In-memory masking and accounting checks without any simulation runs."""
from io import BytesIO
import unittest

import numpy as np

from .clear_ablation import MODES, SCHEMA, audit, masked_models, summarize


class ClearanceAblationTests(unittest.TestCase):
    def test_only_disabled_rows_change(self):
        original = dict(schema=SCHEMA, weight=np.ones((2, 6)), bias=np.ones(2),
                        rear_calf_gain=1.1, rear_calf_slope=-.2)
        residual = np.arange(1., 29.).reshape(4, 7)
        buf = BytesIO()
        np.savez(buf, residual=residual, **original)
        models = masked_models(buf.getvalue())
        for mode, keep, zero in [('timing', slice(2), slice(2, 4)),
                                 ('amplitude', slice(2, 4), slice(2))]:
            with np.load(BytesIO(models[mode]), allow_pickle=False) as model:
                for key, value in original.items():
                    np.testing.assert_array_equal(model[key], value)
                np.testing.assert_array_equal(model['residual'][keep], residual[keep])
                np.testing.assert_array_equal(model['residual'][zero], 0.)

    def test_invalid_residual_rejected(self):
        for residual in (np.zeros((7, 4)), np.full((4, 7), np.nan)):
            buf = BytesIO()
            np.savez(buf, schema=SCHEMA, residual=residual)
            with self.assertRaises(ValueError):
                masked_models(buf.getvalue())

    def test_arm_summaries_keep_missing_values_separate(self):
        p = {mode+'_'+k: 1 for mode in MODES for k in (*audit.FLAGS, 'steps_active', *audit.MEASURES)}
        q = dict(p, timing_rear2_edge_mm=None, timing_active_pass=0, amplitude_rear2_edge_mm=-1.)
        stats = summarize([p, q])
        self.assertEqual(stats['timing']['rates']['active_pass'], .5)
        self.assertEqual(stats['timing']['rear2_edge_mm']['missing'], 1)
        self.assertEqual(stats['amplitude']['rear2_edge_mm']['positive_rate'], .5)


if __name__ == '__main__':
    unittest.main()
