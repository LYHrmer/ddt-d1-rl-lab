"""Support accumulated inside the speed window, including regular tread support."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import balance_load as load


class TestBalanceLoad(unittest.TestCase):
    def test_fractional_window_endpoints(self):
        times = [.0034, .005, .007, .0083]
        self.assertEqual(load.overlap(0, []), 0.)
        self.assertAlmostEqual(load.overlap(1, times[:1]), .0006)
        self.assertAlmostEqual(load.overlap(4, times), .0003)
        self.assertEqual(load.overlap(5, times), 0.)
        self.assertAlmostEqual(sum(load.overlap(i, times) for i in range(10)), .0049)

    def test_positive_vertical_force_in_either_contact_order(self):
        # Normals point upward for terrain first and downward for wheel first.
        # Include a second point on the front wheel, an inactive point, a body
        # collision and a horizontal contact with downward friction.
        def contact(a, b, z, active=True):
            return SimpleNamespace(geom1=a, geom2=b, efc_address=0 if active else -1,
                                   frame=np.array([0.,0.,z,0.,0.,1.-abs(z),0.,0.,0.]))
        contacts = [contact(1,10,1), contact(12,2,-1), contact(1,10,1),
                    contact(2,11,1,False), contact(1,30,1), contact(2,13,0)]
        p = SimpleNamespace(m=None, d=SimpleNamespace(contact=contacts))
        a = load.LoadAudit.__new__(load.LoadAudit)
        a.times, a.count = [.001], 0
        a.terrain, a.platforms = {1,2}, {2:0}
        a.wheels = {10:0,11:1,12:2,13:3}
        a.duration = a.instant_gap = a.ground = 0.
        a.force, a.loads = np.zeros(6), [0.]*4
        def force(m, d, i, out):
            out[:3] = [100., -25., 0.]
        with patch.object(load.SupportAudit, 'record'), patch.object(load.mj, 'mj_contactForce', force):
            a.record(p, None)
        self.assertEqual(a.loads, [.2, 0., .1, 0.])
        self.assertEqual(a.ground, .2)
        self.assertEqual(a.instant_gap, .1)
        self.assertAlmostEqual(a.duration, .001)

    def test_signed_cancellation_and_pairing(self):
        r = load.totals([3.,1.,1.,3.], 4., 6.)
        self.assertEqual((r['gap_ns'],r['gap_pct'],r['instant_gap_pct']), (0.,0.,75.))
        self.assertEqual(r['front_pct'], 50.)
        other = load.totals([2.,2.,1.,1.], 1., 3.)
        rows = [dict(case=5,mode='after',**other),dict(case=5,mode='before',**r)]
        report = load.summarize(rows)
        self.assertEqual(report['delta']['gap_ns']['mean'], 2.)
        self.assertEqual(report['delta']['instant_gap_ns']['mean'], -3.)
        with self.assertRaises(ValueError):
            load.summarize(rows+rows)

    def test_physics_matches_ordinary_episode(self):
        spec = ('low', .5, 0., 42, -.15)
        meta = load.audit.metadata(0,spec)
        std, _, _ = load.audit.measure(load.audit.BASELINE, meta, 'before')
        r = load.measure((load.audit.BASELINE,meta,'before'))
        reference = {k:'' if v is None else str(v) for k,v in std.items()}
        load.verify(r, reference)
        with self.assertRaises(ValueError):
            load.verify(r, reference | {'speed_std_mps':'-1'})
        self.assertGreater(r['ground_ns'],0.)
        self.assertGreater(r['platform_ns'],0.)
        self.assertGreater(r['total_load_ns'],r['upward_impulse_ns'])
        self.assertGreaterEqual(r['instant_gap_ns'],r['gap_ns'])
        self.assertLessEqual(r['instant_gap_pct'],100.)
        self.assertAlmostEqual(r['front_load_ns'],r['fl_ns']+r['fr_ns'])
        self.assertAlmostEqual(r['rear_load_ns'],r['rl_ns']+r['rr_ns'])


if __name__ == '__main__':
    unittest.main()
