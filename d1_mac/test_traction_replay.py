"""D1 contact provenance, matched replay timestamps and previous controller."""
from types import SimpleNamespace
import unittest

import numpy as np

from . import traction_replay as replay


class TractionReplayTests(unittest.TestCase):
    def test_telemetry_preserves_sign_and_contact_threshold(self):
        actor = SimpleNamespace(force=[20.,20.01,90.,70.],height=[0.,0.,.045,.013],
                                valid=[True,True,True,False],correction=[.005,-.003])
        row = replay.telemetry(actor)
        self.assertEqual(row['contact'],[False,True])
        self.assertEqual(row['valid'],[True,False])
        np.testing.assert_allclose(row['raw'],[40.,16.])
        np.testing.assert_allclose(row['delta'],[5.,-3.])
        np.testing.assert_allclose(row['corrected'],[45.,13.])
        actor.correction[0] = np.nan
        with self.assertRaises(ValueError):
            replay.telemetry(actor)

    def test_cannot_attribute_on_proximity_alone(self):
        rows = [dict(source=[None,None],contact=[True,True],delta=[2.,-4.],lift=[.4]*4)
                for _ in range(5)]
        self.assertEqual(replay.cue_points(rows),{})

    def test_same_44112_layout_and_motor_delay(self):
        scene = replay.paired(replay.Encoder())
        current,old = scene['clips']
        self.assertTrue(current['report']['traction'])
        self.assertFalse(old['report']['traction'])
        self.assertEqual(current['report']['audit']['layout'],old['report']['audit']['layout'])
        self.assertEqual(old['report']['audit']['terminal'],'outside')
        self.assertAlmostEqual(old['report']['duration_s'],17.20)
        self.assertEqual(old['report']['peak_correction_mm'],[0.,0.])
        frames,delays = replay.schedule(scene)
        stamps = {f[0] for f in frames}
        self.assertEqual(len(stamps),len(delays))
        self.assertTrue(all(e['tick'] in stamps for e in scene['events']))
        for clip in (current,old):
            r = clip['report']
            self.assertEqual(len(clip['rows']),r['ticks']+1)
            self.assertIn(r['ticks'],stamps)
            for key,ref in [('peak_lateral_m','max_y_m'),('peak_yaw_deg','yaw_deg')]:
                self.assertAlmostEqual(r[key],r['audit'][ref])
            self.assertAlmostEqual(max(r['peak_correction_mm']),r['audit']['rear_max_mm'])
        cue,rows = scene['cue'],current['rows']
        focus = scene['focus']
        self.assertEqual(focus['rock4_old'],343)
        self.assertEqual(focus['yaw_tick'],364)
        self.assertAlmostEqual(abs(focus['old_deg']),old['report']['peak_yaw_deg'])
        for clip,which in ((current,'rock4_new'),(old,'rock4_old')):
            t = focus[which]
            self.assertTrue(all(max(row['fourth'])<=20 for row in clip['rows'][:t]))
            self.assertGreater(max(clip['rows'][t]['fourth']),20)
        j,i = cue['side'],cue['correction']
        self.assertLess(cue['contact'],i)
        self.assertEqual(rows[i]['source'][j],cue['contact'])
        self.assertGreater(rows[cue['contact']]['front'][j],20.)
        self.assertAlmostEqual(cue['raw_mm']+cue['delta_mm'],cue['corrected_mm'])
        self.assertEqual(cue['lift'],i+1)
        self.assertEqual(cue['lift_rad'],rows[i+1]['lift'][j+2])
        self.assertAlmostEqual(cue['fourth_n'],rows[cue['contact']]['fourth'][j])
        for key in ('contact','correction','lift','rock4','yaw'):
            index = next(i for i,frame in enumerate(frames) if frame[0]==scene['shots'][key])
            self.assertEqual(delays[index],1000)
            self.assertAlmostEqual(frames[index][1]*delays[index],replay.STEP_MS)


if __name__=='__main__':
    unittest.main()
