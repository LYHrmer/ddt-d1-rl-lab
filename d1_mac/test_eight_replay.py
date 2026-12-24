"""Exercise replay alignment against the archived high-speed failure, independent of the new fit."""
from functools import partial
import json
import unittest

import numpy as np

from . import eight_replay as replay

view = replay.view
ARCHIVE = replay.BASELINE.parent/'audit'


class EightReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        metadata = json.loads((ARCHIVE/'terrain/summary.json').read_text())
        hashes = dict(before_sha256=metadata['before_sha256'],after_sha256=replay.digest(replay.BASELINE))
        cls.specs,cls.pairs,cls.totals,cls.risers = replay.inputs(ARCHIVE,hashes)

    def test_complete_cohort_and_priority(self):
        self.assertEqual(set(self.pairs),set(range(55,61)))
        self.assertEqual(self.totals['after']['n'],6)
        self.assertEqual(len(self.risers),48)
        pairs = {n:dict(after=dict(pair['after'])) for n,pair in self.pairs.items()}
        pairs[59]['after']['hit']='1'
        self.assertEqual(replay.order(pairs)[:3],[59,60,58])
        with self.assertRaisesRegex(ValueError,'hashes'):
            replay.inputs(ARCHIVE,dict(after_sha256='mismatch'))

    def test_speed_failure_preserves_terminal_force_and_missing_edge(self):
        m = self.specs[59]
        kind,grade,rises,gaps = view.terrain.ROUTES[replay.ROUTE]
        world = view.terrain.course(kind,seed=m['layout'],grade=grade,d435=True,
                                    stair_geometry=tuple(tuple(v/1000. for v in xs) for xs in (rises,gaps)))
        driver = view.MapRecorder(view.terrain.TimingDriver(m['seed'],replay.BASELINE,d435=True),'after')
        data = []
        frames,rec = view.reproduce(driver,world,m,audit=partial(replay.AxleLoads,recordings=data),
                                    saved=self.pairs[59]['after'])
        self.assertEqual(rec['result']['term'],1)
        self.assertIsNone(rec['risers'][-1]['rear_edge_ms'])
        for s in rec['risers']:
            replay.verify_riser(s,self.risers[59,'after',s['step']])
        with self.assertRaisesRegex(ValueError,'Missing measurement'):
            replay.verify_riser(dict(rear_edge_ms=0),self.risers[59,'after',4])
        loads = replay.reduce_loads(data[0],rec)
        self.assertEqual(loads.shape,(len(frames)-1,4))
        self.assertTrue(np.all(loads[:,2:]<=loads[:,:2]+1.e-8))
        self.assertGreater(loads[:,3].max(),0.)
        np.testing.assert_allclose(loads[-1],np.mean(data[0][-10:],axis=0))
        for j,axle in enumerate(replay.AXLES):
            impulse = sum(float(self.risers[59,'after',s][axle+'_upward_impulse_ns']) for s in range(1,5))
            self.assertAlmostEqual(loads[:,j+2].sum()*replay.STEP_MS/1000.,impulse,places=7)

    def test_reject_shifted_and_impossible_loads(self):
        for raw in (np.zeros((9,4)),np.zeros((10,3)),np.full((10,4),np.nan),
                    np.tile([1.,2.,3.,1.],(10,1))):
            with self.assertRaises(ValueError):
                replay.reduce_loads(raw,dict(ticks=2))

    def test_player_controls_and_shared_model(self):
        page = replay.player((view.HERE/'robust_replay.html').read_text())
        for label in ('轮组承重','过沿前台阶支撑','失稳前','D435 局部高程图','峰值俯仰'):
            self.assertIn(label,page)
        for token in ('__D1_META__','__D1_GZIP__','__THREE_LICENSE__','__THREE_MODULE__','window.d1='):
            self.assertEqual(page.count(token),1)


if __name__=='__main__':
    unittest.main()
