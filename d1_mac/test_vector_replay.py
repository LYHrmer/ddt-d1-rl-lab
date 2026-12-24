"""Physics timing, wheel commands, and paired output for the three-axis demo."""
import math
import unittest

import numpy as np

from . import vector_replay as replay


class VectorReplayTests(unittest.TestCase):
    def test_body_velocity_uses_only_preceding_ten_steps(self):
        rows = [dict(x=1.,y=t*replay.DT,yaw=90.) for t in range(15)]
        self.assertEqual(replay.velocity(rows,0),(0.,0.,0.))
        rows[0]['y'] = 123.
        np.testing.assert_allclose(replay.velocity(rows,14),(1.,0.,0.),atol=1e-12)
        rows[14]['yaw'] = 110.
        self.assertAlmostEqual(replay.velocity(rows,14)[2],math.radians(20.)/(10*replay.DT))

    def test_pair_recorded_from_same_initial_state(self):
        enc = replay.Encoder()
        stride = len(enc.ids)*7*4
        initial = len(enc.binary)
        scene = replay.paired(enc,'diagonal')
        a,b = scene['clips']
        self.assertEqual(a['offset'],initial)
        self.assertEqual(b['offset'],initial+stride*201)
        self.assertEqual(len(enc.binary),initial+stride*402)
        self.assertEqual(scene['ticks'],200)
        for c in (a,b):
            self.assertEqual(len(c['rows']),201)
            request = [r['request'] for r in c['rows'][1:]]
            self.assertEqual(request,[[.6,.18,0.]]*150+[[0.,0.,0.]]*50)
            summary = c['report']
            self.assertIsNone(summary['terminal'])
            self.assertFalse(summary['hit'])
            self.assertAlmostEqual(summary['duration_s'],4.)
            self.assertGreaterEqual(summary['max_abs_yaw_deg'],abs(summary['yaw_deg']))
            self.assertGreater(summary['dy_m'],.3)
        self.assertGreater(a['report']['dx_m'],1.2)
        self.assertLess(abs(b['report']['dx_m']),.08)
        self.assertEqual(enc.binary[initial:initial+stride],enc.binary[b['offset']:b['offset']+stride])

    def test_identical_steps_are_rejected(self):
        enc = replay.Encoder()
        tr = replay.Track(enc)
        session = replay.drive_server.Session('flat')
        zero = dict(vx=0.,vy=0.,yaw_rate=0.)
        tr.record(session.p,zero,{})
        with self.assertRaisesRegex(ValueError,'Non-contiguous'):
            tr.record(session.p,zero,{})

    def test_manual_cruise_is_capped(self):
        enc = replay.Encoder()
        clip = replay.plain(enc,'speed',True)
        self.assertEqual([p['vx'] for p in clip['report']['phases']],[.8,0.])
        self.assertEqual(clip['report']['ticks'],340)
        self.assertGreater(clip['report']['dx_m'],3.5)


if __name__=='__main__':
    unittest.main()
