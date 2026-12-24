"""Regression tests for timing, direction of command changes and carrier reset."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session, world_for
from .step_env import DT
from .stride_policy import Stride
from .tempo_audit import changes, run, speed_changes
from .tempo_policy import Tempo, INIT, LOW, HIGH, load, save


class TempoTests(unittest.TestCase):
    def test_parameters(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/'weights.json'
            save(p,INIT)
            np.testing.assert_array_equal(load(p),INIT)
            for bad in (LOW-.1, HIGH+.1, INIT[1:], np.full_like(INIT,float('nan'))):
                with self.assertRaises(ValueError):
                    save(p,bad)
            p.write_text(p.read_text().replace('tempo-v1','unknown'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(p)

    @staticmethod
    def step(a,cmd):
        a.hubs = [0.]*4
        return a.step(None,np.eye(3),np.zeros(3),.6,cmd,np.zeros(6),np.zeros(2))

    def test_unloaded_extension(self):
        a,b = Tempo(INIT), Stride()
        for actor in (a,b):
            actor.map.z[0][7] = .06
            actor.force = [0.,220.,215.,0.]
        for _ in range(4):
            for x,y in zip(self.step(a,.67),self.step(b,.67),strict=True):
                np.testing.assert_array_equal(x,y)
        self.assertEqual(a.variation,0.)
        self.assertGreater(a.held[0],0.)
        a.map.z[0].clear()
        legs,_,_ = self.step(a,.54)
        self.assertGreater(a.decel,0.)
        self.assertGreater(-legs[0,2],a.flex[0])
        first = a.variation
        a.force = [160.,100.,80.,90.]
        legs,_,_ = self.step(a,.54)
        self.assertLess(a.variation,first)
        self.assertEqual(-legs[0,2],a.flex[0])
        self.step(a,.67)
        self.assertLess(a.decel,0.)
        a.reset()
        self.assertIsNone(a.prev_cmd)
        self.assertEqual((a.variation,a.support_trend,a.decel),(0.,0.,0.))
        self.assertEqual(a.held,[0.]*4)

    def test_clock(self):
        for key,name,seed,start,sw in [
                ('quad_50123','quad_cross',50123,.67,changes()),
                ('quad_48131_slow','quad_split',48131,.52,speed_changes(.52)),
                ('quad_48131','quad_split',48131,.68,speed_changes(.68))]:
            s = Session(key,support=False)
            self.assertIs(s.world,world_for(name,seed))
            self.assertIs(type(s.quad),Tempo)
            offset = s.p.tick
            v = start
            for when,next_speed in sw:
                tick = math.ceil(when/DT)
                s.p.tick = offset+tick-1
                self.assertEqual(s._pace(start,0.,0.),v)
                s.p.tick += 1
                self.assertEqual(s._pace(start,0.,0.),next_speed)
                self.assertEqual(s._pace(start,.1,0.),start)
                self.assertEqual(s._pace(start,0.,.3),start)
                self.assertEqual(s._pace(.59,0.,0.),.59)
                self.assertEqual(s._pace(0.,0.,0.),0.)
                v = next_speed
        self.assertIs(type(Session('quad_cross',tempo=False).quad),Stride)
        self.assertIsNone(Session('flat').quad)

    def test_original_termination(self):
        # The old actor is accessible regardless of which policy ships by default.
        r = run('quad_cross',50123,.67,mode='old',switches=changes(),detail=False)
        self.assertEqual(r['terminal'],'fallen')
        self.assertAlmostEqual(r['time_s'],9.68)
        self.assertAlmostEqual(r['x'],6.016,places=3)
