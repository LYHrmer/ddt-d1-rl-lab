"""Selection, replay integrity and offline single-vehicle controls."""
import unittest

from . import terrain_replay as view
from .robust_replay import HERE


class TerrainReplayTests(unittest.TestCase):
    def test_rank_and_denominators(self):
        def row(case, mode='after', park=0, active=0, hit=0, ratio=''):
            return dict(case=str(case), route='stairs_70', mode=mode, reached=park,
                        park_pass=park, active_pass=active, hit=hit, traverse_ratio=ratio,
                        uncrossed_step='' if park else '3', steps_active=active*4)
        rows = [row(1), row(2, park=1), row(3, park=1, active=1),
                row(4, park=1, active=1, hit=1, ratio='1.08'),
                row(5, park=1, active=1, hit=1, ratio='.99'),
                row(6, mode='before', park=1, active=1, hit=1, ratio='1.00')]
        selected, totals = view.select(rows, 'stairs_70')
        self.assertEqual(selected['case'], '5')
        self.assertEqual(totals, dict(n=5, park_pass=4, active_pass=3, hit=2))
        self.assertEqual(view.select(rows[:3], 'stairs_70')[0]['case'], '3')
        self.assertEqual(view.select(rows[:2], 'stairs_70')[0]['case'], '2')
        self.assertEqual(view.select(rows[:1], 'stairs_70')[0]['case'], '1')

    def test_actual_mixed_route(self):
        meta = next(m for m in view.terrain.cases() if m['route']=='mixed_60' and m['approach']==4)
        weights = view.terrain.BASELINE
        rows, _ = view.terrain.run_pair((weights, meta))
        archived = {k:str(v) if v is not None else '' for k,v in rows[1].items()}
        profile, frames, clip = view.replay(weights, meta, archived)
        self.assertEqual(len(clip['risers']), 4)
        self.assertGreater(len(profile), 20)
        self.assertEqual(clip['ticks'], len(frames))
        self.assertEqual(clip['result'], rows[1])
        self.assertIn('cross_ms', clip['risers'][0])

    def test_template(self):
        page = view.player((HERE/'robust_replay.html').read_text())
        self.assertIn("arms=['after']", page)
        self.assertIn('普通通过', page)
        self.assertNotIn('clips().before', page)
        self.assertIn('window.d1=', page)
        for marker in ('__D1_META__','__D1_GZIP__','__THREE_LICENSE__','__THREE_MODULE__'):
            self.assertEqual(page.count(marker), 1)


if __name__ == '__main__':
    unittest.main()
