"""Check motor command timing and post-hoc window totals in the Chain viewer."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .chain_replay import drive_meter, extra_controls, verify_motor, windows


class ChainReplayTests(unittest.TestCase):
    def test_delayed_torque_and_traction(self):
        d = SimpleNamespace(qfrc_actuator=np.zeros(22))
        d.qfrc_actuator[9:22:4] = [-1., 4., 2., 2.]
        p = SimpleNamespace(m=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
                            d=d, applied_share=None, pending_share=None, transferred=0.)
        s = SimpleNamespace(p=p, sensors=SimpleNamespace(record=lambda plant, a: None),
                            grip=SimpleNamespace(in_recovery=False))
        flush = drive_meter(s)
        # Front pushes against rear braking, followed by front braking.
        samples = [(10., -2.)]*5+[(-10., 11.)]*5
        with patch('d1_mac.chain_replay.traction', side_effect=[(0., 0.)]+2*samples):
            self.assertEqual(flush(True)['frontUsefulNs'], 0.)
            p.pending_share = .72
            for _ in range(10):
                s.sensors.record(p, None)
            first = flush(False)
            self.assertIsNone(first['delayedShare'])
            self.assertEqual(first['frontTraction'], 0.)
            self.assertAlmostEqual(first['frontUsefulNs'], .08)
            self.assertEqual(first['frontTorque'], 3.)
            self.assertEqual(first['rearTorque'], 4.)
            self.assertAlmostEqual(first['positiveShare'], .5)
            p.applied_share, p.pending_share = .72, None
            for _ in range(10):
                s.sensors.record(p, None)
            self.assertEqual(flush(False)['delayedShare'], .72)

    def test_readout(self):
        g = SimpleNamespace(in_recovery=True, settle_age=2, chain_action=3,
                            front_prediction=1.5, chain_value=-2.2, rate_pair=(.4, .0),
                            drive_share=-1.)
        self.assertEqual(extra_controls(g)['ratePair'], (.4, .0))
        for key, bad in [('drive_share', -.2), ('rate_pair', (.2,)), ('front_prediction', -1.),
                         ('chain_value', float('nan')), ('chain_action', 1.5)]:
            with patch.object(g, key, bad), self.assertRaises(ValueError):
                extra_controls(g)
        g.in_recovery = False
        self.assertEqual(extra_controls(g), {})

    def test_forecasts_keep_the_original_window(self):
        frames = [dict(t=i*.02, frontUsefulNs=i) for i in range(13)]
        for i in range(1, 13):
            frames[i].update(decisionNumber=1 if i<=10 else 2, chosen=i in (1, 11),
                             mode=0, chainAction=3, prediction=4., chainValue=.2,
                             ratePair=(i*.01, -.12), driveShare=.62 if i%2 else -1)
        records = [dict(decisionTime=0.), dict(decisionTime=.2)]
        windows(frames, records, frames[:8])
        self.assertEqual(records[0]['realized'], sum(range(1, 11)))
        self.assertEqual(records[0]['previousRealized'], sum(range(1, 8)))
        self.assertEqual(records[0]['windowEnd'], .2)
        self.assertEqual(records[1]['realized'], 23)
        self.assertEqual(records[1]['ticks'], 2)
        self.assertIsNone(records[1]['previousRealized'])
        frames[5]['prediction'] = 8.
        with self.assertRaises(ValueError):
            windows(frames, records, frames)

    def test_physical_probe_agreement(self):
        r = dict(pose=1, mode=2, chainAction=1, chainValue=-.17, prediction=3.,
                 blend=(.1, .4, .5), tractionValues=(-.2, .1), decisionTime=.32,
                 realized=2.5, ticks=10)
        data = dict(decisions=[r], tracks=[{}, dict(frames=[
            dict(delayedShare=None, transferred=0.), dict(delayedShare=.72, transferred=.04)])])
        row = dict(choices=[[1, 2, 1, -.17, 3., .1, .4, .5, -.2, .1]],
                   forecasts=[[16, .3, 2.5, True]], requested=1, moved=1, transfer=.04)
        verify_motor(row, data)
        for altered in [dict(row, forecasts=[[15, .3, 2.5, True]]),
                        dict(row, forecasts=[[16, .3, 2.4, True]]),
                        dict(row, forecasts=[[16, .3, 2.5, False]]),
                        dict(row, moved=0), dict(row, transfer=.01)]:
            with self.assertRaises(ValueError):
                verify_motor(altered, data)
