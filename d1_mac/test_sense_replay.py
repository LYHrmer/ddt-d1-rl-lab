"""Replay alignment and detached measurement checks."""
import unittest

from .sense_estimator import predict
from .sense_replay import Session, diagnostics, frame, record, validate, verify_stairs


class SenseReplayTests(unittest.TestCase):
    def test_force_clocks(self):
        session = Session('stairs_80', stair_policy='sense')
        frames = [frame(session)]
        for i in range(4):
            # Evaluate the bus before stepping. The applied estimate and
            # comparison label belong to the same pre-integration pose.
            expected = predict(session.sensors.bus.read(session.p))
            session.command(dict(speed=.6), i*.02)
            session.step(i*.02)
            record(session, frames, .6, 'sense')
            self.assertEqual(frames[-2]['est'], expected)
            self.assertNotIn('est', frames[-1])
        validate(frames, len(frames[0]['poses']), 'sense')
        self.assertEqual(diagnostics(frames)['samples'], 4)

    def test_raw_wheel_errors_exclude_terminal_frame(self):
        frames = [dict(actual=[4., 3., 2., 1.], est=[4., 2., 2., 1.], mode='roll', t=0.),
                  dict(actual=[2., 3., 2., 5.], est=[3., 3., 2., 2.], mode='stairs', t=.02),
                  dict(actual=[100., 100., 100., 100.], t=.04)]
        m = diagnostics(frames)
        self.assertEqual(m['maeN'], 5/8)
        self.assertEqual(m['wheelMaeN'], [.5, .5, 0., 1.5])
        self.assertEqual(m['maxErrorWheel'], 3)
        self.assertEqual(m['maxErrorTime'], .02)
        self.assertEqual(m['modeTicks'], {'roll': 1, 'stairs': 1})

    def test_reject_missing_or_invalid_estimates(self):
        end = dict(t=.02, poses=[[]], actual=[0.]*4)
        start = dict(end, t=0., mode='roll', est=[0.]*4)
        validate([start, end], 1, 'sense')
        for bad in [dict(end, t=0.), dict(start, est=[0.]*3),
                    dict(start, est=[float('nan')]*4), dict(start, actual=[-1.]*4)]:
            with self.assertRaises(ValueError):
                validate([bad, end], 1, 'sense')
        with self.assertRaises(ValueError):
            validate([start, dict(end, est=[0.]*4)], 1, 'sense')

    def test_reject_changed_frozen_result(self):
        track = dict(state='finish', seconds=4.8, endX=3.1, peakPitchDeg=12.,
                     active=3, supportNs=56., rmse=.15, impulsesNs=[22., 14., 8., 4., 2.])
        ref = dict(state='finish', seconds=4.8, end_x_m=3.1, peak_pitch_deg=12.,
                   active_steps=3, upward_Ns=56., speed_rmse_mps=.15)
        verify_stairs(track, ref, track['impulsesNs'])
        with self.assertRaises(ValueError):
            verify_stairs(track, dict(ref, state='fallen'), track['impulsesNs'])
        with self.assertRaises(ValueError):
            verify_stairs(track, ref, [22., 14., 8., 4., 3.])


if __name__ == '__main__':
    unittest.main()
