"""Check vetoes independently from the trained actor on the straight lane."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .jump_control import Crossing


class CrossingTest(unittest.TestCase):
    def setUp(self):
        self.cross = Crossing()
        self.plant = SimpleNamespace(tick=0, d=SimpleNamespace(qpos=[0.,0.]))
        patcher = patch('d1_mac.jump_control.jump_vision')
        self.addCleanup(patcher.stop)
        self.camera = patcher.start()
        self.rail = dict(height=.11, depth=.04, distance=2.5, landing='clear')
        self.camera.return_value = self.rail

    def advance(self, request, speed=.8):
        self.plant.tick += 1
        return self.cross.update(self.plant,request,speed,0.,0.,1.28,np.eye(3))

    def runup(self):
        for _ in range(21):
            self.advance('scan')
        self.advance('jump')
        self.assertEqual('runup',self.cross.phase)
        self.plant.d.qpos[0] = 1.45

    def test_no_scan_shortcut(self):
        self.assertEqual(self.advance('jump'),(0.,0.,0.))
        self.assertEqual(self.cross.phase,'aborted')

    def test_missing_or_stale_landing(self):
        self.runup()
        self.camera.return_value = None
        self.assertEqual(self.advance('jump'),(0.,0.,0.))
        self.assertEqual(self.cross.phase,'aborted')
        self.camera.return_value = dict(self.rail,distance=1.05)
        self.assertEqual(self.advance('jump'),(0.,0.,0.))
        self.assertIsNone(self.cross.takeoff)

    def test_blocked_after_selection(self):
        self.runup()
        self.camera.return_value = dict(self.rail,distance=1.05,landing='blocked')
        self.assertEqual(self.advance('jump'),(0.,0.,0.))
        self.assertEqual(self.cross.phase,'aborted')

    def test_stop_during_runup(self):
        self.runup()
        self.camera.return_value = dict(self.rail,distance=1.05)
        self.assertGreater(self.advance('jump')[0],0.)
        self.assertEqual(self.advance(None,0.),(0.,0.,0.))
        self.plant.d.qpos[0] = 1.73
        self.assertEqual(self.advance('jump'),(0.,0.,0.))
        self.assertIsNone(self.cross.takeoff)
        self.assertEqual(self.cross.phase,'aborted')
