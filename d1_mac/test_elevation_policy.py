"""Policy reads the masked map directly, with a compatible 9-column legacy path."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .elevation import ElevationMap, U, PREVIEW_COLS, US
from .elevation_policy import BASELINE, LIMIT, features
from .elevation_train import development, rank
from .elevation_audit import cases
from .elevation_check import Scene, render
from .timing import TimingDriver


ROOT = Path(__file__).parent/'results/elevation'
WEIGHTS = ROOT/'fit/elevation.npz'


class ElevationPolicyTests(unittest.TestCase):
    def test_grid_is_causal_and_full_depth_equivalent(self):
        sparse,gravity,_ = render(Scene('step',.05,.05))
        full,_,_ = render(Scene('step',.05,.05),full=True)
        self.assertTrue(np.array_equal(US,U[PREVIEW_COLS]))
        drivers = [TimingDriver(42,WEIGHTS,d435=True) for _ in range(2)]
        body = np.array([.6,.6,0.,0.,0.,0.,0.,0.],dtype='f')
        for tick in range(8):
            results = [d.step(tick,body,0.,gravity,z if tick%5==0 else None,.43)
                       for d,z in zip(drivers,(sparse,full))]
            self.assertEqual(results[0][0],results[1][0])
            np.testing.assert_array_equal(results[0][1],results[1][1])
            self.assertEqual(results[0][2],results[1][2])
            if tick<2:
                self.assertFalse(drivers[0].map.count.any())
            if tick<7:
                self.assertFalse(results[0][2])
        self.assertEqual(len(results[0][2]),1)

    def test_direct_branch_needs_no_riser_detection(self):
        d = TimingDriver(42,WEIGHTS,d435=True)
        self.assertFalse(getattr(TimingDriver(42,BASELINE,d435=True),'uses_grid',False))
        body = np.zeros(8)
        body[:2] = .6
        d.lift.inertial = .6
        m = d.map
        m.last_tick = 5
        m.count.fill(2)
        m.stamp.fill(2)
        m.z.fill(-.4)
        np.testing.assert_array_equal(d.lift.step(body,.44,[]),0.)
        # Tilt only one lane, without any geometric trigger.
        m.z[24:,13:16] += .04
        f = features(m,body,.6)
        self.assertGreater(np.max(np.abs(f[:-4])),0.)
        self.assertFalse(f[:-4:2].any())
        result = d.lift.step(body,.44,[])
        self.assertGreater(np.linalg.norm(d.lift.correction),0.)
        self.assertTrue(np.all(np.abs(result)<=LIMIT+1.e-9))
        m.z += .12
        np.testing.assert_allclose(features(m,body,.6),f,atol=1.e-12)
        m.count[24:,13:16] = 0
        m.z[24:,13:16] = np.nan
        np.testing.assert_array_equal(d.lift.step(body,.44,[]),0.)
        m.clear()
        np.testing.assert_array_equal(d.lift.step(body,.44,[]),0.)

    def test_inputs_invalid_or_expired(self):
        m = ElevationMap()
        g = np.array([0.,0.,-1.])
        with self.assertRaises(ValueError):
            m.update(1,.1,g)
        with self.assertRaises(ValueError):
            m.update(0,.1,g,np.zeros((120,9)))
        with self.assertRaises(ValueError):
            m.update(0,.1,np.zeros(3),np.zeros((120,80)))
        self.assertEqual(m.last_tick,-1)
        for tick in range(4):
            m.update(tick,0.,g,np.full((120,80),np.nan) if not tick else None)
        self.assertFalse(m.count.any())

    def test_checkpoint_data_and_separation(self):
        selection = json.loads((ROOT/'fit/selection.json').read_text())
        summary = json.loads((ROOT/'audit/summary.json').read_text())
        self.assertEqual(selection['sha256'],digest(WEIGHTS))
        self.assertEqual(selection['baseline_sha256'],digest(BASELINE))
        self.assertEqual(selection['sha256'],summary['after_sha256'])
        self.assertEqual(digest(ROOT/'audit/map.npz'),summary['map_sha256'])
        with np.load(WEIGHTS) as new, np.load(BASELINE) as old, np.load(ROOT/'audit/map.npz') as zero:
            for key in old:
                np.testing.assert_array_equal(new[key],old[key])
            for key in new:
                np.testing.assert_array_equal(new[key] if key!='elevation' else 0.,zero[key])
            self.assertTrue(np.all(np.isfinite(new['elevation'])))
        test = {(seed,speed,x) for _,(_,speed,_,seed,x) in cases()}
        for file in ('training','development'):
            with (ROOT/f'fit/{file}.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertFalse(test & {(int(r['seed']),float(r['speed']),float(r['x'])) for r in rows})
            if file=='training':
                self.assertEqual(selection['episodes'],len(rows))
        for name,ranks in selection['ranks'].items():
            group = [r for r in rows if r['name']==name]
            self.assertEqual(len(group),len(list(development())))
            for r in group:
                for key in ('active','hit','bias','reward'):
                    r[key] = json.loads(r[key]) if r[key] else None
            np.testing.assert_allclose(rank(group),ranks)
        self.assertEqual(selection['selected'],min(selection['ranks'],key=selection['ranks'].get))


if __name__=='__main__':
    unittest.main()
