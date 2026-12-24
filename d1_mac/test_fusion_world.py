"""Geometry and observer checks for the mixed D1 circuit."""
import json
import unittest

import mujoco as mj
import numpy as np

from .fusion_world import GOAL,HOLDOUT,course
from .fusion_audit import HANDOFF_X,_speed,run


class CircuitTests(unittest.TestCase):
    def test_independent_layouts_and_continuous_floor(self):
        self.assertNotIn(0,HOLDOUT)
        self.assertEqual(len(set(HOLDOUT)),16)
        for seed in (0,HOLDOUT[0],HOLDOUT[1]):
            world=course(seed)
            self.assertEqual(world.boxes,course(seed).boxes)
            self.assertEqual(len(world.edges),4)
            first,second=world.boxes
            self.assertEqual(first['y']>0,not seed%2)
            self.assertLess(first['y']*second['y'],0.)
            self.assertLess(first['x']+first['hx'],second['x']-second['hx'])
            self.assertLess(second['x']+second['hx'],10.90)
            self.assertGreater(GOAL-world.edges[-1][0],.60)
            m=world.model
            d=mj.MjData(m)
            mj.mj_forward(m,d)
            for i,b in enumerate(world.boxes):
                geom=m.geom(f'barrier_{i}')
                np.testing.assert_allclose(geom.pos,[b[k] for k in ('x','y','z')])
                np.testing.assert_allclose(geom.size,[b[k] for k in ('hx','hy','hz')])
                self.assertEqual(b['hz'],b['z'])
            # Cast at a side lane, clear of any robot or obstacle.
            for (x0,h0),(x1,h1) in zip(world.profile,world.profile[1:]):
                if x0==x1:
                    self.assertAlmostEqual(h1-h0,.05)
                    continue
                for u in (.1,.5,.9):
                    start=np.array([x0+u*(x1-x0),1.,1.])
                    dist=mj.mj_ray(m,d,start,np.array([0.,0.,-1.]),None,True,-1,
                                   np.full(1,-1,np.int32))
                    self.assertAlmostEqual(1.-dist,h0+u*(h1-h0),places=6)

    def test_speed_uses_first_crossings_and_counts_stalls(self):
        s=np.array([[0.,0.],[.02,.04],[.04,.04],[.06,.03],[.08,.07]])
        self.assertAlmostEqual(_speed(s,.01,.06),.05/.07)
        self.assertIsNone(_speed(s,.01,.12))

    def test_manual_reference_returns_to_original_stair_driver(self):
        trail=[]
        def record(s,cmd,summary):
            if s.obstacle is None:
                trail.append((s.p.d.qpos[0],s.vector_mode,s.target,
                              s.driver.map.last_tick==s.p.tick-1))
        r=run(manual=True,callback=record)
        self.assertIsNotNone(r['handoff_s'])
        self.assertGreaterEqual(trail[0][0],HANDOFF_X)
        # The old vector policy may need a few frames to retract its legs.
        rolling=next(i for i,frame in enumerate(trail) if not frame[1])
        self.assertLess(trail[rolling][0],r['risers'][0]['edge_m'])
        self.assertTrue(all(not vector and (not v or v==.60) and updated
                            for _,vector,v,updated in trail[rolling:]))

    def test_no_optical_input_hits_barrier(self):
        trace=[]
        def record(s,cmd,summary):
            trace.append(summary)
        r=run(blind=True,callback=record)
        self.assertTrue(r['hit'])
        self.assertTrue(trace[-1]['hit'])
        self.assertEqual(r['terminal'],'collision')
        self.assertFalse(r['passed'])
        self.assertEqual(r['crossed'],0)
        self.assertEqual(r['active'],0)
        self.assertIsNone(r['first_seen_s'])
        self.assertEqual(r['box_mps'],[None,None])
        self.assertGreater(r['cruise_mps'],2.)
        self.assertGreater(trace[10]['front_n'],0.)
        self.assertGreater(trace[10]['rear_n'],0.)
        self.assertEqual(len(trace),round(r['elapsed_s']/.02)+1)
        json.dumps(r,allow_nan=False)
